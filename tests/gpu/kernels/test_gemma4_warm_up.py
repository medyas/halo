#!/usr/bin/env python
"""Gemma 4's load-time warm-ups against the steps that follow them: a tiny MoE Gemma 4 at the release head widths
and vocabulary, on Halo's Liger norms, the fused head-norm, sandwich and router-scale kernels, matmul global attention
with the fused score softmax, FlexAttention's sliding graphs and the softcapped head, warmed as the post-load
finalization warms it, then trained at lengths, batches, paddings and supervised counts across every kernel form: no
Triton binary is built and no graph is traced after the warm-up."""

import sys
import time
from unittest.mock import patch

import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from triton.runtime.autotuner import Autotuner, Heuristics
from triton.runtime.jit import JITFunction

from halo.kernels import (
    head_norm_rotary,
    index_gather,
    rms_norm_weight_grad,
    sandwich_norms,
    score_softmax,
    softcapped_cross_entropy,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import bind_softcapped_head, patch_loss_utils_cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention, warm_flex_sliding_kernels
from halo.models.families.gemma4 import apply_gemma4_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.rank_log import log

VOCAB = 262144
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)
# (batch, length, supervised tokens or None for all, padded tail of the last row): global key counts on each side of
# the score softmax's forms (warp, register and lane rows), sliding rows past the window, batch 1 (labels shifted eight
# bytes off their aligned start) and padded batches.
STEPS = (
    (1, 96, None, 0),
    (1, 700, None, 0),
    (1, 1500, None, 0),
    (1, 2600, None, 0),
    (2, 300, None, 0),
    (3, 77, None, 20),
    (1, 700, 16, 0),
    (1, 700, 1, 0),
)
# Kernels each warm-up must have built at least one binary of, so an empty scan cannot pass.
_WARMED = (
    head_norm_rotary._forward_kernel,
    head_norm_rotary._backward_kernel,
    index_gather._index_backward_kernel,
    rms_norm_weight_grad._weight_grad_kernel,
    sandwich_norms._attention_residual_forward_kernel,
    sandwich_norms._feed_forward_residual_backward_kernel,
    sandwich_norms._router_input_forward_kernel,
    sandwich_norms._router_input_backward_kernel,
    score_softmax._softmax_forward_kernel,
    score_softmax._softmax_backward_kernel,
    softcapped_cross_entropy._softcapped_ce_forward_kernel,
    softcapped_cross_entropy._softcapped_ce_backward_kernel,
)


def _tiny_gemma4() -> Gemma4ForCausalLM:
    patch_sdpa_for_wide_heads()
    config = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "vocab_size": VOCAB,
            "num_hidden_layers": 3,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "enable_moe_block": True,
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 64,
            "attention_k_eq_v": True,
            "final_logit_softcapping": 30.0,
        },
        experts_implementation="grouped_mm",
    )
    config._attn_implementation = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(config)
    apply_fused_modules_to_model(model, _LIGER_SPEC, {"rms_norm": True})
    return model.to(device="cuda", dtype=torch.bfloat16).train()


def _jit_kernels() -> dict[str, JITFunction]:
    """Every Triton kernel a loaded module binds at its top level, unwrapped from its autotuner or heuristics."""
    kernels = {}
    for module in list(sys.modules.values()):
        for value in list(getattr(module, "__dict__", {}).values()):
            while isinstance(value, (Autotuner, Heuristics)):
                value = value.fn
            if isinstance(value, JITFunction):
                kernels[f"{value.fn.__module__}.{value.fn.__qualname__}"] = value
    return kernels


def _binaries(kernel: JITFunction) -> set:
    return {(str(device), key) for device, cache in kernel.device_caches.items() for key in cache[0]}


def _snapshot() -> dict[str, set]:
    return {name: _binaries(kernel) for name, kernel in _jit_kernels().items()}


def _labels(ids: torch.Tensor, supervised: int | None, padded: int) -> torch.Tensor:
    labels = ids.clone()
    if supervised is not None:
        labels.fill_(LABEL_IGNORE_INDEX)
        labels[0, 1 : 1 + supervised] = ids[0, 1 : 1 + supervised]
    if padded:
        labels[-1, -padded:] = LABEL_IGNORE_INDEX
    return labels


def _train_step(model, batch: int, seq: int, supervised: int | None, padded: int, num_items) -> None:
    ids = torch.randint(3, VOCAB, (batch, seq), device="cuda")
    mask = torch.ones_like(ids)
    if padded:
        mask[-1, -padded:] = 0
    labels = _labels(ids, supervised, padded)
    out = model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False, num_items_in_batch=num_items)
    out.loss.backward()
    model.zero_grad(set_to_none=True)


def test_no_kernel_compiles_after_the_warm_up():
    model = _tiny_gemma4()
    apply_gemma4_patches()
    assert bind_softcapped_head(model), "the softcapped head did not bind"
    warm_registered_kernels(model)
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    warmed = _snapshot()
    empty = [kernel.fn.__name__ for kernel in _WARMED if not _binaries(kernel)]
    assert not empty, f"the warm-up built no binary of {empty}: the scan would see nothing"
    counters = torch._dynamo.utils.counters
    graphs = counters["stats"]["unique_graphs"]
    with patch.object(torch._dynamo.config, "error_on_recompile", True):
        for batch, seq, supervised, padded in STEPS:
            for num_items in (None, torch.tensor(max(supervised or seq, 1), device="cuda")):
                start = time.perf_counter()
                _train_step(model, batch, seq, supervised, padded, num_items)
                torch.cuda.synchronize()
                log(
                    f"  step {batch}x{seq} supervised={supervised} padded={padded} "
                    f"num_items={num_items is not None}: {1e3 * (time.perf_counter() - start):.1f} ms"
                )
    built = {
        name: sorted(map(str, binaries - warmed.get(name, set())))
        for name, binaries in _snapshot().items()
        if binaries - warmed.get(name, set())
    }
    assert not built, f"built after the warm-up: {built}"
    assert counters["stats"]["unique_graphs"] == graphs, f"{counters['stats']['unique_graphs'] - graphs} new graphs"


@gpu_test_main(exact_world_size=1, prefix="gemma4_warm_up")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    patch_loss_utils_cross_entropy()
    record_check(checks, "no_kernel_compiles_after_the_warm_up", test_no_kernel_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
