#!/usr/bin/env python
"""Tiled causal matmul attention, which ``sdpa_flex_sliding`` runs a mem-efficient-only global call without a mask on
under ``HALO_TILED_GLOBAL_ATTENTION`` (off by default, where such a call keeps matmul attention): its output and input gradients against fp64 at Gemma 4's global shape within mem-efficient SDPA's error, across tile
plans, the calls it takes and refuses, no kernel compile after the warm-up, and a peak no higher than the path it
replaces at the largest batch of each length.
"""

import os
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import masked_softmax
from halo.models.attention import causal_matmul, sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.causal_matmul import causal_matmul_attention, warm_causal_matmul_kernels
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention, warm_flex_sliding_kernels
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Gemma 4 26B-A4B's global layers: 16 query and 2 KV heads, 512 wide, scale 1.0 over RMS-normed queries and keys.
HEADS, KV_HEADS, DIM = 16, 2, 512
# (length, batch): one tile; a short last tile; 1,024-row tiles; 512-row tiles, batch 2.
ACCURACY_CASES = ((256, 1), (1100, 1), (2048, 1), (4096, 2))
# 16k tokens of batch per length up to 8,192 tokens, batch 1 past it.
MEMORY_CASES = ((1024, 16), (2048, 8), (4096, 4), (8192, 2), (16384, 1), (32768, 1))
# Gemma 4 26B-A4B's global layers, whose saved tensors a step without gradient checkpointing holds together.
GLOBAL_LAYERS = 5
# A peak above the replaced path's by more than this fraction fails.
PEAK_GROWTH = 0.15
# The tiled route is opt-in: it changes the bf16 arithmetic.
OPTED_IN = {"HALO_TILED_GLOBAL_ATTENTION": "1"}


def _rms_normed(*shape, generator, dtype=torch.bfloat16) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).to(dtype).requires_grad_()


def _inputs(seq: int, batch: int, seed: int = 0, heads: int = HEADS, kv_heads: int = KV_HEADS, dim: int = DIM):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = _rms_normed(batch, heads, seq, dim, generator=generator)
    k = _rms_normed(batch, kv_heads, seq, dim, generator=generator)
    v = _rms_normed(batch, kv_heads, seq, dim, generator=generator)
    grad = torch.randn(batch, seq, heads, dim, device="cuda", generator=generator).bfloat16()
    return q, k, v, grad


def _grads(out: torch.Tensor, grad: torch.Tensor, inputs) -> list[torch.Tensor]:
    out.backward(grad)
    grads = [out.detach()] + [t.grad for t in inputs]
    for t in inputs:
        t.grad = None
    return grads


def _counting(function, calls: list):
    """Proof the path under test ran: another path would give a close result."""
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def _flex_call(q, k, v, mask=None, **kwargs):
    return sdpa_flex_sliding.flex_sliding_attention(
        causal_attention(q.shape[1], k.shape[1], q.shape[-1]), q, k, v, mask, scaling=1.0, **kwargs
    )[0]


@patch.dict(os.environ, OPTED_IN)
def test_matches_fp64_within_mem_efficient_sdpa_error():
    """Output and input gradients against fp64, each within 1.5x mem-efficient SDPA's own error, the bound the matmul
    path it replaces holds, at every tile plan."""
    group = HEADS // KV_HEADS
    for seq, batch in ACCURACY_CASES:
        q, k, v, grad = _inputs(seq, batch, seed=seq)
        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
        scores = q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2)
        expected = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1) @ v64.repeat_interleave(group, 1)
        del scores
        expected = expected.transpose(1, 2)
        expected.backward(grad.double())
        reference = [expected.detach(), q64.grad, k64.grad, v64.grad]
        del expected, q64, k64, v64

        calls = []
        with patch.object(
            causal_matmul._CausalMatmulAttention, "apply", _counting(causal_matmul._CausalMatmulAttention.apply, calls)
        ):
            tiled = _grads(_flex_call(q, k, v), grad, (q, k, v))
        assert calls == [1], f"{seq} x{batch}: the call must take the tiled path"
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), is_causal=True, scale=1.0
            ).transpose(1, 2)
        sdpa = _grads(out, grad, (q, k, v))
        tiles = len(causal_matmul._plan_tiles(batch, HEADS, seq))
        for name, got, floor, want in zip(
            ("output", "query grad", "key grad", "value grad"), tiled, sdpa, reference, strict=True
        ):
            err, sdpa_err = fro_rel_err(got, want), fro_rel_err(floor, want)
            log(f"  {seq} x{batch} ({tiles} tiles) {name}: tiled {err:.2e}, mem-efficient SDPA {sdpa_err:.2e}")
            assert err <= 1.5 * sdpa_err, f"{seq} x{batch} {name}: {err:.2e} against SDPA's {sdpa_err:.2e}"
        del reference, tiled, sdpa
        torch.cuda.empty_cache()
    assert [len(causal_matmul._plan_tiles(b, HEADS, s)) for s, b in ACCURACY_CASES] == [1, 2, 2, 8], "premise"


def test_frozen_inputs_and_no_grad_change_nothing():
    """A frozen input skips its products only: the output is bitwise the all-trained run's and each gradient it
    still takes matches that run's (an unread tile or a missing product moves it by O(1))."""
    q, k, v, grad = _inputs(1100, 2, seed=1)
    full = _grads(causal_matmul_attention(q, k, v, 1.0), grad, (q, k, v))
    for trained in ("q", "k", "v", "qk"):
        inputs = [t.detach().clone().requires_grad_(name in trained) for name, t in zip("qkv", (q, k, v), strict=True)]
        out = causal_matmul_attention(*inputs, 1.0)
        out.backward(grad)
        assert torch.equal(out.detach(), full[0]), trained
        for name, t, want in zip("qkv", inputs, full[1:], strict=True):
            assert (t.grad is None) == (name not in trained), (trained, name)
            if t.grad is not None:
                assert fro_rel_err(t.grad, want) < 1e-4, f"trained {trained}: {name} gradient"
    with torch.no_grad():
        assert torch.equal(causal_matmul_attention(q, k, v, 1.0), full[0]), "no_grad"


@patch.dict(os.environ, OPTED_IN)
def test_dispatch_takes_only_causal_square_calls():
    """The mem-efficient-only global calls attending causally take the tiled path: no mask, or one exactly causal per
    row. A padded or packed mask, an explicit non-causal call, a query count other than the key count and fp64 keep
    matmul attention, and a head flash runs keeps SDPA until the flash backend is off. Under autocast the inputs reach
    the kernel in its dtype."""
    calls, dtypes = [], []
    real = causal_matmul._CausalMatmulAttention.apply

    def spy(q, k, v, scale):
        calls.append(1)
        dtypes.append({q.dtype, k.dtype, v.dtype})
        return real(q, k, v, scale)

    q, k, v, _ = _inputs(300, 2, seed=2)
    causal = torch.ones(300, 300, dtype=torch.bool, device="cuda").tril()[None, None]
    with patch.object(causal_matmul._CausalMatmulAttention, "apply", spy):
        _flex_call(q, k, v)
        _flex_call(q, k, v, causal.expand(2, 1, 300, 300).clone())
        assert calls == [1, 1], "an unmasked causal call and an exactly causal mask"
        padded = causal.expand(2, 1, 300, 300).clone()
        padded[1, :, :, 250:] = False
        packed = causal.expand(2, 1, 300, 300).clone()
        packed[0, :, 200:, :200] = False
        _flex_call(q, k, v, padded)
        _flex_call(q, k, v, packed)
        _flex_call(q, k, v, is_causal=False)
        _flex_call(q[:, :, :40], k, v)
        _flex_call(*(t.detach().double() for t in (q, k, v)))
        assert calls == [1, 1], "a padded or packed mask, is_causal=False, 40 queries over 300 keys or fp64 ran tiled"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _flex_call(*(t.detach().float() for t in (q, k, v)))
        assert dtypes[-1] == {torch.bfloat16}, dtypes
        narrow = _inputs(300, 1, seed=3, heads=4, kv_heads=1, dim=128)[:3]
        flash = torch.backends.cuda.flash_sdp_enabled()
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            _flex_call(*narrow)
            assert len(calls) == 3, "a 128-wide head with flash on keeps SDPA"
            torch.backends.cuda.enable_flash_sdp(False)
            _flex_call(*narrow)
            assert len(calls) == 4, "a 128-wide head with flash off takes the tiled path"
        finally:
            torch.backends.cuda.enable_flash_sdp(flash)


def _gemma4_config(layer_types: list[str]) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=DIM,
        num_global_key_value_heads=1,
        sliding_window=64,
        layer_types=layer_types,
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )


@patch.dict(os.environ, OPTED_IN)
def test_every_global_layer_runs_tiled_at_batch_above_one():
    """Gemma 4 26B-A4B's layer pattern (five sliding layers to one global, five global): rows of exactly the batch's
    length, with the collator's all-ones mask or none, run every global layer on the tiled path at batch 2 and 4. A
    mask reaching those layers would leave them on the replaced paths silently."""
    patch_sdpa_for_wide_heads()
    config = _gemma4_config((["sliding_attention"] * 5 + ["full_attention"]) * GLOBAL_LAYERS)
    config._attn_implementation = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(config).cuda().to(torch.bfloat16)
    calls = []
    counted = _counting(causal_matmul._CausalMatmulAttention.apply, calls)
    for batch in (2, 4):
        ids = torch.randint(3, 256, (batch, 300), device="cuda")
        for mask in (torch.ones_like(ids), None):
            calls.clear()
            with patch.object(causal_matmul._CausalMatmulAttention, "apply", counted):
                model(input_ids=ids, attention_mask=mask, labels=ids, use_cache=False).loss.backward()
            label = "all-ones mask" if mask is not None else "no mask"
            assert len(calls) == GLOBAL_LAYERS, f"batch {batch}, {label}: {len(calls)} tiled calls, want 5"


def test_unsupported_inputs_are_refused():
    q, k, v, _ = _inputs(64, 1, seed=4)
    refused = {
        "fp64": (q.double(), k.double(), v.double()),
        "mixed dtypes": (q.float(), k, v),
        "KV not dividing the heads": (q[:, :15], k, v),
        "fewer queries than keys": (q[:, :, :32], k, v),
        "value width": (q, k, v[..., :256]),
    }
    for case, inputs in refused.items():
        try:
            causal_matmul_attention(*inputs, 1.0)
        except ValueError as error:
            assert "causal_matmul_attention" in str(error), error
        else:
            raise AssertionError(f"{case} was not refused")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    kernels = (masked_softmax._causal_softmax_forward_kernel, masked_softmax._softmax_backward_kernel)
    return sum(len(kernel.device_caches[device][0]) for kernel in kernels)


def _clear_kernel_caches() -> None:
    for kernel in (masked_softmax._causal_softmax_forward_kernel, masked_softmax._softmax_backward_kernel):
        kernel.device_caches.clear()


def test_no_compile_after_the_warm_up():
    """After the warm-up no call compiles, whatever the length, batch, width, tile plan or trained inputs: a mid-step
    compile stalls the other ranks in the next collective."""
    _clear_kernel_caches()
    warm_causal_matmul_kernels(dtype=torch.bfloat16, device=torch.device("cuda"))
    warmed = _compiled_binaries()
    assert warmed == 4, f"{warmed} binaries: the forward and three backward forms"
    cases = [(1, 1, "qkv", 512), (7, 1, "qkv", 512), (1100, 2, "q", 512), (2049, 1, "v", 128), (4096, 2, "kv", 512)]
    for seq, batch, trained, dim in cases:
        q, k, v, grad = _inputs(seq, batch, seed=seq, dim=dim)
        inputs = [t.detach().requires_grad_(name in trained) for name, t in zip("qkv", (q, k, v), strict=True)]
        causal_matmul_attention(*inputs, 1.0).backward(grad)
        with torch.no_grad():
            causal_matmul_attention(q, k, v, 0.5)
    assert _compiled_binaries() == warmed, f"{_compiled_binaries() - warmed} binaries compiled after the warm-up"


@patch.dict(os.environ, OPTED_IN)
def test_the_model_warm_up_compiles_the_tiled_kernels():
    """``warm_flex_sliding_kernels``, which every load runs, warms them for a model with a 512-wide global layer."""
    config = _gemma4_config(["full_attention"])
    config._attn_implementation = register_flex_sliding_attention()
    _clear_kernel_caches()
    warm_flex_sliding_kernels(Gemma4ForCausalLM(config), dtype=torch.bfloat16)
    assert _compiled_binaries() == 4, _compiled_binaries()


@patch.dict(os.environ, {"HALO_TILED_GLOBAL_ATTENTION": "0"})
def test_the_default_keeps_causal_calls_on_matmul_attention():
    """Off the opt-in, a causal global call within the budget runs the base's matmul attention, output and gradients
    bitwise, and the model warm-up compiles no tiled kernel."""
    calls = []
    q, k, v, grad = _inputs(300, 2, seed=6)
    with patch.object(
        causal_matmul._CausalMatmulAttention, "apply", _counting(causal_matmul._CausalMatmulAttention.apply, calls)
    ):
        got = _grads(_flex_call(q, k, v), grad, (q, k, v))
    want = _grads(sdpa_flex_sliding._matmul_global_attention(q, k, v, None, 1.0, True), grad, (q, k, v))
    assert calls == [], "the default ran the tiled path"
    for name, g, w in zip(("output", "query grad", "key grad", "value grad"), got, want, strict=True):
        assert torch.equal(g, w), name
    config = _gemma4_config(["full_attention"])
    config._attn_implementation = register_flex_sliding_attention()
    _clear_kernel_caches()
    warm_flex_sliding_kernels(Gemma4ForCausalLM(config), dtype=torch.bfloat16)
    assert _compiled_binaries() == 0, _compiled_binaries()


def _peak_gib(step) -> float:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


@patch.dict(os.environ, OPTED_IN)
def test_peak_is_no_higher_than_the_replaced_path():
    """At the largest batch of each length, a step over Gemma 4 26B-A4B's five global layers (every forward, then the
    backward, as without gradient checkpointing) peaks within PEAK_GROWTH of the path the calls took before: matmul
    attention within its budget, mem-efficient SDPA past it. Inputs included; one layer's peak is logged beside it."""
    patch_sdpa_for_wide_heads()
    module = causal_attention(HEADS, KV_HEADS, DIM)
    for seq, batch in MEMORY_CASES:
        layers = [_inputs(seq, batch, seed=5 + layer)[:3] for layer in range(GLOBAL_LAYERS)]
        grad = _inputs(seq, batch, seed=4)[3]
        within_budget = (
            batch * HEADS * seq * seq * sdpa_flex_sliding._SAVED_BYTES_PER_SCORE
            <= sdpa_flex_sliding.MATMUL_GLOBAL_BUDGET_BYTES
        )

        def replaced(q, k, v):
            if within_budget:
                return sdpa_flex_sliding._matmul_global_attention(q, k, v, None, 1.0, True)
            return sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS["sdpa"](module, q, k, v, None, scaling=1.0)[0]

        def step(attend, count):
            for tensor in (t for inputs in layers for t in inputs):
                tensor.grad = None
            outs = [attend(*inputs) for inputs in layers[:count]]
            torch.autograd.backward(outs, [grad] * count)

        step(_flex_call, 1)  # Allocator and library warm-up.
        step(replaced, 1)
        peaks = {
            (name, count): _peak_gib(lambda attend=attend, count=count: step(attend, count))
            for name, attend in (("tiled", _flex_call), ("replaced", replaced))
            for count in (1, GLOBAL_LAYERS)
        }
        path = "matmul" if within_budget else "mem-efficient SDPA"
        log(
            f"  {seq} x{batch} peak GiB, tiled / {path}: one layer {peaks['tiled', 1]:.2f} / "
            f"{peaks['replaced', 1]:.2f}, {GLOBAL_LAYERS} layers {peaks['tiled', GLOBAL_LAYERS]:.2f} / "
            f"{peaks['replaced', GLOBAL_LAYERS]:.2f}"
        )
        after, before = peaks["tiled", GLOBAL_LAYERS], peaks["replaced", GLOBAL_LAYERS]
        assert after <= (1 + PEAK_GROWTH) * before, f"{seq} x{batch}: {after:.2f} GiB against {before:.2f} on {path}"


@gpu_test_main(exact_world_size=1, prefix="causal_matmul")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "matches_fp64_within_mem_efficient_sdpa_error", test_matches_fp64_within_mem_efficient_sdpa_error
    )
    record_check(checks, "frozen_inputs_and_no_grad_change_nothing", test_frozen_inputs_and_no_grad_change_nothing)
    record_check(
        checks,
        "every_global_layer_runs_tiled_at_batch_above_one",
        test_every_global_layer_runs_tiled_at_batch_above_one,
    )
    record_check(
        checks,
        "dispatch_takes_only_causal_square_calls",
        test_dispatch_takes_only_causal_square_calls,
    )
    record_check(checks, "unsupported_inputs_are_refused", test_unsupported_inputs_are_refused)
    record_check(checks, "no_compile_after_the_warm_up", test_no_compile_after_the_warm_up)
    record_check(
        checks, "the_model_warm_up_compiles_the_tiled_kernels", test_the_model_warm_up_compiles_the_tiled_kernels
    )
    record_check(checks, "peak_is_no_higher_than_the_replaced_path", test_peak_is_no_higher_than_the_replaced_path)
    record_check(
        checks,
        "the_default_keeps_causal_calls_on_matmul_attention",
        test_the_default_keeps_causal_calls_on_matmul_attention,
    )
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
