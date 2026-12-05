#!/usr/bin/env python
"""The fused head-norm rotary kernels against an fp64 reference, at Gemma 4 26B-A4B's head geometries and its own rotary
tables (the proportional partial rotary of the global layers included): every output and gradient within what upstream's
bf16 ops lose, one binary per flag set whatever the batch or length, and a tiny Gemma 4 with the patch installed against
upstream's forward, frozen norms and recompute included."""

import copy
from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import head_norm_rotary as hnr
from halo.kernels.head_norm_rotary import (
    HeadNormLaunch,
    head_rms_norm_rotary,
    key_value_rms_norm_rotary,
    warm_head_norm_rotary_kernels,
)
from halo.models.families import gemma4
from halo.models.families.gemma4 import apply_gemma4_patches, warm_gemma4_attention_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err

EPS = 1e-6
# Gemma 4 26B-A4B: hidden 2816, sliding layers 16 query / 8 key-value heads of 256, global layers 16 / 2 heads of 512
# with keys reused as values, and the release's rotary parameters.
RELEASE_TEXT_CONFIG = {
    "hidden_size": 2816,
    "head_dim": 256,
    "global_head_dim": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 2,
    "attention_k_eq_v": True,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
}
# (name, layer type, heads, head_dim, weighted and rotated, keys emit values)
GEOMETRIES = (
    ("sliding_query", "sliding_attention", 16, 256, True, False),
    ("sliding_key", "sliding_attention", 8, 256, True, False),
    ("sliding_value", "sliding_attention", 8, 256, False, False),
    ("global_query", "full_attention", 16, 512, True, False),
    ("global_key_value", "full_attention", 2, 512, True, True),
)
# Batch and length, on and off the edges of every program's tile.
TOKEN_SHAPES = ((1, 1), (1, 33), (3, 77), (2, 1000), (1, 4096))
# A kernel result's error against fp64 may reach this many times upstream's: the weightless norm rounds once on both
# sides, so the two sit within rounding noise of each other.
UPSTREAM_ERROR_RATIO_MAX = 1.02
FP32_TOL = 1e-5
# What a wrong kernel must miss by, against the same reference.
WRONG_ERROR_MIN = 1e-2
# A whole bf16 model: the kernels' summed gradient error over upstream's, and the loss's relative error.
MODEL_ERROR_RATIO_MAX = 1.1
MODEL_LOSS_TOL = 2e-3
FP32_MODEL_TOL = 1e-4


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _rotary_tables(layer_type: str, batch: int, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(Gemma4TextConfig(**RELEASE_TEXT_CONFIG)).cuda()
    positions = torch.arange(seq, device="cuda")[None].expand(batch, seq)
    return rotary(torch.zeros(1, device="cuda", dtype=torch.bfloat16), positions, layer_type)


def _upstream_heads(x, head_dim, weight=None, cos=None, sin=None):
    """Halo's unfused path: torch's fused RMSNorm, upstream's rotary in the activation dtype, then the transpose."""
    heads = F.rms_norm(x.view(*x.shape[:-1], -1, head_dim), (head_dim,), weight, EPS)
    if cos is not None:
        heads = gemma4_modeling.apply_rotary_pos_emb(heads, cos.to(x.dtype), sin.to(x.dtype), unsqueeze_dim=2)
    return heads.transpose(1, 2)


def _upstream(x, head_dim, weight, cos, sin, emit_values):
    if emit_values:
        return _upstream_heads(x, head_dim, weight, cos, sin), _upstream_heads(x, head_dim)
    return (_upstream_heads(x, head_dim, weight, cos, sin),)


def _kernel(x, head_dim, weight, cos, sin, emit_values):
    if emit_values:
        return key_value_rms_norm_rotary(x, head_dim, EPS, weight, cos, sin, EPS)
    return (head_rms_norm_rotary(x, head_dim, EPS, weight, cos, sin),)


def _results(fn, x, weight, cos, sin, head_dim, emit_values, cotangents, dtype):
    """Outputs, then the gradients of ``x`` and ``weight``, from leaves cast to ``dtype``."""
    x = x.detach().to(dtype).requires_grad_(True)
    leaves = [x]
    if weight is not None:
        weight = weight.detach().to(dtype).requires_grad_(True)
        leaves.append(weight)
    outs = fn(x, head_dim, weight, cos, sin, emit_values)
    grads = torch.autograd.grad(outs, leaves, [c.to(dtype) for c in cotangents[: len(outs)]])
    return [*outs, *grads]


def _inputs(geometry, batch: int, seq: int, dtype: torch.dtype, seed: int = 0):
    _name, layer_type, heads, head_dim, weighted, emit_values = geometry
    generator = _generator(seed)
    x = (3 * torch.randn(batch, seq, heads * head_dim, device="cuda", generator=generator)).to(dtype)
    weight = (1 + 0.3 * torch.randn(head_dim, device="cuda", generator=generator)).to(dtype) if weighted else None
    cos, sin = _rotary_tables(layer_type, batch, seq) if weighted else (None, None)
    cotangents = [torch.randn(batch, heads, seq, head_dim, device="cuda", generator=generator) for _ in range(2)]
    return x, weight, cos, sin, head_dim, emit_values, cotangents


def _errors(kernel, geometry, batch: int, seq: int, dtype: torch.dtype) -> list[tuple[float, float]]:
    """``(kernel, upstream)`` relative errors against fp64, for each output and gradient."""
    inputs = _inputs(geometry, batch, seq, dtype)
    got = _results(kernel, *inputs, dtype)
    rounded = _results(_upstream, *inputs, dtype)
    exact = _results(_upstream, *inputs, torch.float64)
    for a, b in zip(got, rounded, strict=True):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), (a.dtype, a.shape, b.dtype, b.shape)
    return [(fro_rel_err(a, e), fro_rel_err(r, e)) for a, r, e in zip(got, rounded, exact, strict=True)]


def test_bf16_error_is_no_worse_than_upstreams():
    for geometry in GEOMETRIES:
        for batch, seq in TOKEN_SHAPES:
            for kernel_error, upstream_error in _errors(_kernel, geometry, batch, seq, torch.bfloat16):
                assert kernel_error <= UPSTREAM_ERROR_RATIO_MAX * upstream_error, (
                    geometry[0], batch, seq, kernel_error, upstream_error
                )  # fmt: skip


def test_fp32_matches_fp64():
    for geometry in GEOMETRIES:
        for batch, seq in ((1, 33), (2, 1000)):
            for kernel_error, _ in _errors(_kernel, geometry, batch, seq, torch.float32):
                assert kernel_error <= FP32_TOL, (geometry[0], batch, seq, kernel_error)


def test_outputs_are_head_major_and_take_strided_cotangents():
    """The attention call reads ``[B, H, S, D]``; a cotangent in upstream's transposed layout gives the same
    gradients as a contiguous one."""
    x, weight, cos, sin, head_dim, _, (cotangent, _) = _inputs(GEOMETRIES[0], 2, 77, torch.bfloat16)
    x.requires_grad_(True)
    out = head_rms_norm_rotary(x, head_dim, EPS, weight, cos, sin)
    assert out.is_contiguous() and out.shape == (2, 16, 77, head_dim), (out.shape, out.stride())
    transposed = cotangent.to(torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2)
    (strided,) = torch.autograd.grad(out, x, transposed, retain_graph=True)
    (plain,) = torch.autograd.grad(out, x, cotangent.to(torch.bfloat16).contiguous())
    assert torch.equal(strided, plain)


def test_a_frozen_weight_takes_no_gradient():
    x, weight, cos, sin, head_dim, _, (cotangent, _) = _inputs(GEOMETRIES[3], 1, 33, torch.bfloat16)
    x.requires_grad_(True)
    out = head_rms_norm_rotary(x, head_dim, EPS, weight, cos, sin)
    out.backward(cotangent.to(torch.bfloat16))
    assert weight.grad is None and x.grad is not None


class _Altered:
    """A kernel launcher whose argument ``index`` passes through ``alter``."""

    def __init__(self, kernel, index: int, alter):
        self.kernel, self.index, self.alter = kernel, index, alter

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            args = list(args)
            args[self.index] = self.alter(args[self.index])
            return self.kernel[grid](*args, **kwargs)

        return launch


def test_a_wrong_kernel_fails():
    """Each comparison must see its bug class: unrotated keys, a dropped weight, a gradient off the wrong rows."""
    wrong = (
        ("_forward_kernel", 3, torch.zeros_like, GEOMETRIES[4]),  # sin
        ("_forward_kernel", 1, torch.ones_like, GEOMETRIES[0]),  # weight
        ("_backward_kernel", 3, torch.zeros_like, GEOMETRIES[3]),  # sin
        ("_backward_kernel", 5, torch.zeros_like, GEOMETRIES[4]),  # the values' gradient
    )
    for name, index, alter, geometry in wrong:
        with patch.object(hnr, name, _Altered(getattr(hnr, name), index, alter)):
            worst = max(kernel_error for kernel_error, _ in _errors(_kernel, geometry, 2, 77, torch.bfloat16))
        assert worst > WRONG_ERROR_MIN, (name, index, geometry[0], worst)


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """No batch, length, cotangent layout or frozen weight may select a binary the warm-up did not build, as an unseen
    one would stall one rank mid-step."""
    kernels = (hnr._forward_kernel, hnr._backward_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    for _name, _layer_type, _heads, head_dim, weighted, emit_values in GEOMETRIES:
        dtype = torch.bfloat16 if weighted else None
        warm_head_norm_rotary_kernels(
            torch.device("cuda"), HeadNormLaunch(torch.bfloat16, dtype, dtype, head_dim, emit_values)
        )
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for geometry in GEOMETRIES:
        for batch, seq in TOKEN_SHAPES:
            for frozen in (False, True):
                x, weight, cos, sin, head_dim, emit_values, cotangents = _inputs(geometry, batch, seq, torch.bfloat16)
                x.requires_grad_(True)
                if weight is not None:
                    weight.requires_grad_(not frozen)
                outs = _kernel(x, head_dim, weight, cos, sin, emit_values)
                strided = [c.to(torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2) for c in cotangents]
                torch.autograd.grad(outs, x, strided[: len(outs)])
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a shape compiled a new binary"


def test_the_output_takes_upstreams_dtype():
    """Upstream's rotary multiplies heads in the projection's dtype by the tables, so its keys take their promotion
    (fp32 under autocast over fp32 parameters) and its values the projection's dtype."""
    geometry = GEOMETRIES[4]
    for dtype, table_dtype in (
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ):
        x, weight, cos, sin, head_dim, _, _ = _inputs(geometry, 1, 33, dtype)
        cos, sin = cos.to(table_dtype), sin.to(table_dtype)
        keys, values = key_value_rms_norm_rotary(x, head_dim, EPS, weight, cos, sin, EPS)
        heads = F.rms_norm(x.view(*x.shape[:-1], -1, head_dim), (head_dim,), weight, EPS)
        upstream = gemma4_modeling.apply_rotary_pos_emb(heads, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        assert (keys.dtype, values.dtype) == (upstream.dtype, dtype), (dtype, table_dtype, keys.dtype, values.dtype)
        assert fro_rel_err(keys, upstream) <= 1e-2, (dtype, table_dtype, fro_rel_err(keys, upstream))


def _tiny_model(dtype: torch.dtype, seed: int = 0) -> Gemma4ForCausalLM:
    """Gemma 4 at its release head widths: a sliding layer and a global one with keys as values."""
    torch.manual_seed(seed)
    config = Gemma4TextConfig(
        **TINY_GEMMA4_WIDE_HEAD_CONFIG,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        attn_implementation="eager",
    )
    return Gemma4ForCausalLM(config).to(device="cuda", dtype=dtype).train()


def _loss_and_grads(model, *, upstream: bool) -> tuple[float, dict[str, torch.Tensor]]:
    """One training step's loss and gradients, through upstream's attention forward or the fused one."""
    model.zero_grad(set_to_none=True)
    ids = torch.randint(0, model.config.vocab_size, (2, 96), device="cuda", generator=_generator(5))
    forward = gemma4.UPSTREAM_ATTENTION_FORWARD if upstream else gemma4._fused_attention_forward
    with patch.object(gemma4_modeling.Gemma4TextAttention, "forward", forward):
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    return loss.item(), {name: p.grad.double() for name, p in model.named_parameters() if p.grad is not None}


def _total_error(grads: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> float:
    assert grads.keys() == reference.keys(), sorted(set(grads) ^ set(reference))
    return sum(fro_rel_err(grads[name], reference[name]) for name in reference)


def test_model_bf16_error_is_no_worse_than_upstreams():
    """Against an fp64 copy of the same bf16 weights, through upstream's forward."""
    model = _tiny_model(torch.bfloat16)
    exact_loss, exact = _loss_and_grads(copy.deepcopy(model).double(), upstream=True)
    upstream_loss, upstream = _loss_and_grads(model, upstream=True)
    calls = []
    real = gemma4.head_rms_norm_rotary
    with patch.object(gemma4, "head_rms_norm_rotary", lambda *a, **k: calls.append(1) or real(*a, **k)):
        loss, grads = _loss_and_grads(model, upstream=False)
    assert calls, "the fused forward never reached the kernel"
    kernel_error, upstream_error = _total_error(grads, exact), _total_error(upstream, exact)
    assert kernel_error <= MODEL_ERROR_RATIO_MAX * upstream_error, (kernel_error, upstream_error)
    assert abs(loss - exact_loss) <= MODEL_LOSS_TOL * abs(exact_loss), (loss, upstream_loss, exact_loss)


def test_model_matches_upstream_at_fp32():
    model = _tiny_model(torch.float32)
    upstream_loss, upstream = _loss_and_grads(model, upstream=True)
    loss, grads = _loss_and_grads(model, upstream=False)
    assert abs(loss - upstream_loss) <= FP32_MODEL_TOL * abs(upstream_loss), (loss, upstream_loss)
    worst = max(fro_rel_err(grads[name], upstream[name]) for name in upstream)
    assert worst <= FP32_MODEL_TOL, worst


def test_frozen_norms_and_recompute_match_a_plain_run():
    """Frozen q/k norms take no gradient, and a reentrant recompute of each decoder layer reproduces the plain step."""
    model = _tiny_model(torch.float32)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.endswith(("q_norm.weight", "k_norm.weight")))
    _, plain = _loss_and_grads(model, upstream=False)
    _, upstream = _loss_and_grads(model, upstream=True)
    assert plain.keys() == upstream.keys(), sorted(set(plain) ^ set(upstream))
    assert not [name for name in plain if name.endswith(("q_norm.weight", "k_norm.weight"))]
    assert max(fro_rel_err(plain[name], upstream[name]) for name in upstream) <= FP32_MODEL_TOL
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    _, recomputed = _loss_and_grads(model, upstream=False)
    worst = max(fro_rel_err(recomputed[name], plain[name]) for name in plain)
    assert worst <= FP32_MODEL_TOL, worst


def test_the_model_warm_up_covers_its_attention():
    model = _tiny_model(torch.bfloat16)
    for kernel in (hnr._forward_kernel, hnr._backward_kernel):
        kernel.device_caches.clear()
    warm_gemma4_attention_kernels(model)
    warm = [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)]
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    _loss_and_grads(model, upstream=False)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("norm" not in name)
    _loss_and_grads(model, upstream=False)
    assert [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)] == warm


def test_the_model_warm_up_covers_fp32_parameters_under_autocast():
    """fp32 parameters reach the kernels in bf16 and fp16, the weights and tables kept fp32 under autocast and cast
    with the projections under a mixed-precision policy, here a cast copy of the model."""
    model = _tiny_model(torch.float32)
    for kernel in (hnr._forward_kernel, hnr._backward_kernel):
        kernel.device_caches.clear()
    warm_gemma4_attention_kernels(model)
    warm = [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)]
    _loss_and_grads(model, upstream=False)
    for dtype in (torch.bfloat16, torch.float16):
        with torch.autocast("cuda", dtype=dtype):
            _loss_and_grads(model, upstream=False)
        _loss_and_grads(copy.deepcopy(model).to(dtype), upstream=False)
    assert [_compiled_binaries(kernel) for kernel in (hnr._forward_kernel, hnr._backward_kernel)] == warm


@gpu_test_main(exact_world_size=1, prefix="head_norm_rotary", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    apply_gemma4_patches()
    record_check(checks, "bf16_error_is_no_worse_than_upstreams", test_bf16_error_is_no_worse_than_upstreams)
    record_check(checks, "fp32_matches_fp64", test_fp32_matches_fp64)
    record_check(
        checks,
        "outputs_are_head_major_and_take_strided_cotangents",
        test_outputs_are_head_major_and_take_strided_cotangents,
    )
    record_check(checks, "a_frozen_weight_takes_no_gradient", test_a_frozen_weight_takes_no_gradient)
    record_check(checks, "a_wrong_kernel_fails", test_a_wrong_kernel_fails)
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    record_check(
        checks, "model_bf16_error_is_no_worse_than_upstreams", test_model_bf16_error_is_no_worse_than_upstreams
    )
    record_check(checks, "model_matches_upstream_at_fp32", test_model_matches_upstream_at_fp32)
    record_check(
        checks, "frozen_norms_and_recompute_match_a_plain_run", test_frozen_norms_and_recompute_match_a_plain_run
    )
    record_check(checks, "the_output_takes_upstreams_dtype", test_the_output_takes_upstreams_dtype)
    record_check(checks, "the_model_warm_up_covers_its_attention", test_the_model_warm_up_covers_its_attention)
    record_check(
        checks,
        "the_model_warm_up_covers_fp32_parameters_under_autocast",
        test_the_model_warm_up_covers_fp32_parameters_under_autocast,
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
