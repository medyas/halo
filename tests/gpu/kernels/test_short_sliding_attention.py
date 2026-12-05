#!/usr/bin/env python
"""Sliding layers over no more keys than their window, which attend plain causally: by
default (``HALO_SHORT_SLIDING_ATTENTION=0`` keeps transformers' mask and SDPA) they get no mask, and
``sdpa_flex_sliding`` runs them on FA3 where it imports, else compiled FlexAttention, within mem-efficient SDPA's
error at Gemma 4's sliding shape, with nothing compiled after the warm-up.
"""

import os
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.hardware import is_hopper_gpu
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention, warm_flex_sliding_kernels
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Gemma 4 26B-A4B's sliding layers: 16 query and 8 KV heads, 256 wide, scale 1.0, a window of 1,024.
HEADS, KV_HEADS, DIM, WINDOW = 16, 8, 256, 1024
# The tiny model's window: past one 128-token tile, so FlexAttention takes a row of its length.
TINY_WINDOW = 256
SLIDING_LAYERS = 5
# Pinned rather than read from the default, so a test's route does not depend on the environment it runs in.
SWITCHED_ON = {"HALO_SHORT_SLIDING_ATTENTION": "1"}


def _route_counts():
    """Spies on the two kernels a short sliding call can take, so a silent fall to SDPA shows."""
    counts = {"flash": 0, "flex": 0}
    flash, flex = sdpa_flex_sliding._flash_causal_attention, sdpa_flex_sliding._block_sparse_attention

    def flash_spy(*args, **kwargs):
        counts["flash"] += 1
        return flash(*args, **kwargs)

    def flex_spy(*args, **kwargs):
        counts["flex"] += 1
        return flex(*args, **kwargs)

    patches = (
        patch.object(sdpa_flex_sliding, "_flash_causal_attention", flash_spy),
        patch.object(sdpa_flex_sliding, "_block_sparse_attention", flex_spy),
    )
    return counts, patches


def _routes():
    """The route this GPU takes first, and FlexAttention with no flash kernel found."""
    first = "flash" if sdpa_flex_sliding._find_causal_flash_kernel() is not None else "flex"
    return [
        (first, nullcontext()),
        ("flex", patch.object(sdpa_flex_sliding, "_find_causal_flash_kernel", lambda: None)),
    ]


def _rms_normed(*shape, generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16().requires_grad_()


def _grads(out, grad, inputs):
    for t in inputs:
        t.grad = None
    out.backward(grad)
    return [out.detach(), *(t.grad for t in inputs)]


def test_the_flash_build_is_found_on_hopper():
    """The premise of the FA3 route on this image: a Hopper GPU finds FA3's dense kernel."""
    found = sdpa_flex_sliding._find_causal_flash_kernel()
    assert (found is not None) == is_hopper_gpu(), found


@patch.dict(os.environ, SWITCHED_ON)
def test_matches_fp64_within_mem_efficient_sdpa_error():
    """Output and input gradients against fp64 at one key short of the window and at the window, batch 1 and 4,
    each within 1.5x mem-efficient SDPA's own error, on every route this GPU has."""
    patch_sdpa_for_wide_heads()
    group = HEADS // KV_HEADS
    module = causal_attention(HEADS, KV_HEADS, DIM, sliding_window=WINDOW)
    for seq in (WINDOW - 1, WINDOW):
        for batch in (1, 4):
            generator = torch.Generator(device="cuda").manual_seed(seq + batch)
            q = _rms_normed(batch, HEADS, seq, DIM, generator=generator)
            k = _rms_normed(batch, KV_HEADS, seq, DIM, generator=generator)
            v = _rms_normed(batch, KV_HEADS, seq, DIM, generator=generator)
            grad = torch.randn(batch, seq, HEADS, DIM, device="cuda", generator=generator).bfloat16()
            q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
            causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
            scores = q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2)
            expected = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1) @ v64.repeat_interleave(group, 1)
            expected.transpose(1, 2).backward(grad.double())
            reference = [expected.transpose(1, 2).detach(), q64.grad, k64.grad, v64.grad]
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), is_causal=True, scale=1.0
                ).transpose(1, 2)
            floor = _grads(out, grad, (q, k, v))
            for route, forced in _routes():
                counts, spies = _route_counts()
                with spies[0], spies[1], forced:
                    out, _ = sdpa_flex_sliding.flex_sliding_attention(
                        module, q, k, v, None, scaling=1.0, sliding_window=WINDOW
                    )
                got = _grads(out, grad, (q, k, v))
                assert counts[route] == 1 and sum(counts.values()) == 1, f"{seq} x{batch} {route}: {counts}"
                for name, g, f, want in zip(
                    ("output", "query grad", "key grad", "value grad"), got, floor, reference, strict=True
                ):
                    err, floor_err = fro_rel_err(g, want), fro_rel_err(f, want)
                    log(f"  {seq} x{batch} {route} {name}: {err:.2e}, mem-efficient SDPA {floor_err:.2e}")
                    assert err <= 1.5 * floor_err, f"{seq} x{batch} {route} {name}: {err:.2e} vs {floor_err:.2e}"


def _tiny_gemma4() -> Gemma4ForCausalLM:
    patch_sdpa_for_wide_heads()
    config = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "num_hidden_layers": SLIDING_LAYERS + 1,
            "sliding_window": TINY_WINDOW,
            "layer_types": ["sliding_attention"] * SLIDING_LAYERS + ["full_attention"],
        }
    )
    config._attn_implementation = register_flex_sliding_attention()
    torch.manual_seed(0)
    return Gemma4ForCausalLM(config).cuda().to(torch.bfloat16)


@patch.dict(os.environ, SWITCHED_ON)
def test_a_row_as_long_as_the_window_builds_no_sliding_mask():
    """At the window every sliding layer gets no mask and runs the route this GPU has, batch 1 and 4, with the
    collator's all-ones mask or none; one token longer, each gets its window's mask and runs masked FlexAttention."""
    model = _tiny_gemma4()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    real = ALL_ATTENTION_FUNCTIONS[sdpa_flex_sliding.SDPA_FLEX_SLIDING]
    sliding_masks = []

    def spy(module, query, key, value, attention_mask, *args, **kwargs):
        if kwargs.get("sliding_window") is not None:
            sliding_masks.append(attention_mask)
        return real(module, query, key, value, attention_mask, *args, **kwargs)

    registry = patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {sdpa_flex_sliding.SDPA_FLEX_SLIDING: spy})
    for route, forced in _routes():
        for seq, batch in ((TINY_WINDOW, 1), (TINY_WINDOW, 4), (TINY_WINDOW + 1, 2)):
            ids = torch.randint(3, 256, (batch, seq), device="cuda")
            for mask in (torch.ones_like(ids), None):
                sliding_masks.clear()
                counts, spies = _route_counts()
                with registry, spies[0], spies[1], forced:
                    model(input_ids=ids, attention_mask=mask, labels=ids, use_cache=False).loss.backward()
                case = f"{route}, {seq} x{batch}, {'all-ones mask' if mask is not None else 'no mask'}"
                assert len(sliding_masks) == SLIDING_LAYERS, case
                if seq <= TINY_WINDOW:
                    assert all(m is None for m in sliding_masks), f"{case}: a sliding mask was built"
                    assert counts[route] == SLIDING_LAYERS and sum(counts.values()) == SLIDING_LAYERS, (case, counts)
                else:
                    assert all(m is not None for m in sliding_masks), case
                    assert counts == {"flash": 0, "flex": SLIDING_LAYERS}, (case, counts)
                log(f"  {case}: {counts}")


@patch.dict(os.environ, SWITCHED_ON)
def test_no_compile_after_the_warm_up():
    """The warm-up's masked graphs serve FlexAttention's short rows, lengths, batches and grad modes included, and FA3
    takes them after its own warm-up load: Dynamo raises on any recompile."""
    model = _tiny_gemma4()
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    warmed = counters["stats"]["unique_graphs"]
    with patch.object(torch._dynamo.config, "error_on_recompile", True):
        for route, forced in _routes():
            for seq, batch, grad_mode in ((TINY_WINDOW, 1, True), (200, 2, True), (TINY_WINDOW, 3, False)):
                ids = torch.randint(3, 256, (batch, seq), device="cuda")
                counts, spies = _route_counts()
                with spies[0], spies[1], forced:
                    with torch.set_grad_enabled(grad_mode):
                        out = model(input_ids=ids, labels=ids, use_cache=False)
                    if grad_mode:
                        out.loss.backward()
                assert counts[route] == SLIDING_LAYERS, (route, seq, batch, counts)
    assert counters["stats"]["unique_graphs"] == warmed, f"{counters['stats']['unique_graphs'] - warmed} new graphs"


@patch.dict(os.environ, {"HALO_SHORT_SLIDING_ATTENTION": "0"})
def test_switched_off_keeps_the_sliding_mask_and_sdpa():
    """Switched off, a row as long as the window reaches every sliding layer with transformers' mask and runs it on
    neither FA3 nor FlexAttention: the base's dense-mask SDPA call."""
    model = _tiny_gemma4()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    real = ALL_ATTENTION_FUNCTIONS[sdpa_flex_sliding.SDPA_FLEX_SLIDING]
    sliding_masks = []

    def spy(module, query, key, value, attention_mask, *args, **kwargs):
        if kwargs.get("sliding_window") is not None:
            sliding_masks.append(attention_mask)
        return real(module, query, key, value, attention_mask, *args, **kwargs)

    registry = patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {sdpa_flex_sliding.SDPA_FLEX_SLIDING: spy})
    ids = torch.randint(3, 256, (2, TINY_WINDOW), device="cuda")
    counts, spies = _route_counts()
    with registry, spies[0], spies[1]:
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert len(sliding_masks) == SLIDING_LAYERS and all(m is not None for m in sliding_masks), sliding_masks
    assert counts == {"flash": 0, "flex": 0}, counts


@gpu_test_main(exact_world_size=1, prefix="short_sliding")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "the_flash_build_is_found_on_hopper", test_the_flash_build_is_found_on_hopper)
    record_check(
        checks, "matches_fp64_within_mem_efficient_sdpa_error", test_matches_fp64_within_mem_efficient_sdpa_error
    )
    record_check(
        checks,
        "a_row_as_long_as_the_window_builds_no_sliding_mask",
        test_a_row_as_long_as_the_window_builds_no_sliding_mask,
    )
    record_check(checks, "no_compile_after_the_warm_up", test_no_compile_after_the_warm_up)
    record_check(
        checks, "switched_off_keeps_the_sliding_mask_and_sdpa", test_switched_off_keeps_the_sliding_mask_and_sdpa
    )
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
