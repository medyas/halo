#!/usr/bin/env python
"""Matmul attention with its score-sized passes fused (``halo/kernels/score_softmax.py``) against the unfused ops, bit
for bit: output and query, key and value gradients at Gemma 4's global shape (16 query and 2 KV heads of 512, keys
and values off one projection) at 1k x1, 1k x16, 2k x1 and 4k x1; masked, scaled and every kernel form's row lengths;
the bytes saved for backward and the peak; unsupported calls left unfused; the self-check passing here and failing a
wrong kernel; and no compile after it."""

import os
from unittest.mock import patch

import torch

from halo.kernels import score_softmax
from halo.models.attention import sdpa_flex_sliding
from tests.common.harness import gpu_test_main, record_check

HEADS, KV_HEADS, DIM = 16, 2, 512
# (batch, tokens): the scored points whose global layers fit the matmul budget.
SHAPES = ((1, 1024), (16, 1024), (1, 2048), (1, 4096))
UNFUSED = {"HALO_FUSED_GLOBAL_SOFTMAX": "0"}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _assert_same_bits(got: torch.Tensor, want: torch.Tensor, name: str) -> None:
    assert got.dtype == want.dtype and got.shape == want.shape, (name, got.dtype, want.dtype, got.shape, want.shape)
    differ = int((_bits(got) != _bits(want)).sum())
    assert differ == 0, f"{name}: {differ} of {want.numel()} elements differ in their bits"


def _rms_normed(x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    normed = x.float() * x.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
    return (normed if weight is None else normed * weight).bfloat16()


def _gemma_inputs(batch: int, seq: int, dim: int = DIM, seed: int = 0):
    """Leaves ``q`` and the shared key/value projection, and keys (normed with a weight) and values (without) off it,
    as Gemma 4's global layers build them."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, HEADS, seq, dim, device="cuda", generator=generator).bfloat16().requires_grad_()
    projection = torch.randn(batch, KV_HEADS, seq, dim, device="cuda", generator=generator).bfloat16()
    projection.requires_grad_()
    weight = 1 + 0.1 * torch.randn(dim, device="cuda", generator=generator)
    grad = torch.randn(batch, seq, HEADS, dim, device="cuda", generator=generator).bfloat16()
    return q, projection, weight, grad


def _run(q, projection, weight, grad, mask=None, scaling=1.0, unfused=False):
    """Output and the query, key, value and projection gradients of one call."""
    q.grad = projection.grad = None
    key, value = _rms_normed(projection, weight), _rms_normed(projection)
    key.retain_grad()
    value.retain_grad()
    with patch.dict(os.environ, UNFUSED if unfused else {}):
        out = sdpa_flex_sliding._matmul_global_attention(q, key, value, mask, scaling, True)
    out.backward(grad)
    return out.detach(), q.grad, key.grad, value.grad, projection.grad


def _fused_calls(fn) -> int:
    calls = []
    real = sdpa_flex_sliding._FusedScoreSoftmax.apply
    with patch.object(sdpa_flex_sliding._FusedScoreSoftmax, "apply", lambda *a: calls.append(1) or real(*a)):
        fn()
    return len(calls)


def _compare(inputs, label, **kwargs) -> None:
    fused = []
    assert _fused_calls(lambda: fused.extend(_run(*inputs, **kwargs))) == 1, f"{label}: the fused path did not run"
    unfused = _run(*inputs, unfused=True, **kwargs)
    for name, got, want in zip(("output", "dq", "dk", "dv", "dkv projection"), fused, unfused, strict=True):
        _assert_same_bits(got, want, f"{label} {name}")


def test_gemma4_global_layers_are_unfused_bit_for_bit():
    for batch, seq in SHAPES:
        _compare(_gemma_inputs(batch, seq), f"{seq}x{batch}")
        torch.cuda.empty_cache()


def _packed_mask(batch: int, seq: int, heads: int, documents: tuple[int, ...]) -> torch.Tensor:
    positions = torch.arange(seq, device="cuda")
    document = torch.bucketize(positions, torch.tensor(documents, device="cuda").cumsum(0), right=True)
    allowed = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
    return allowed.expand(batch, heads, seq, seq).contiguous()


def test_masked_and_scaled_calls_are_unfused_bit_for_bit():
    """Packed documents (a mask over one or every head), the default scale, and each kernel form's row lengths: warp
    rows, 128-, 256- and 512-thread backwards and the register forward."""
    q, projection, weight, grad = _gemma_inputs(2, 1024, dim=64, seed=1)
    for heads in (1, HEADS):
        mask = _packed_mask(2, 1024, heads, (300, 1, 500, 223))
        _compare((q, projection, weight, grad), f"packed over {heads} head(s)", mask=mask)
    for seq in (96, 1028, 1536, 2560):
        inputs = _gemma_inputs(1, seq, dim=64, seed=seq)
        _compare(inputs, f"{seq} tokens causal scaled", scaling=64**-0.5)
        _compare(inputs, f"{seq} tokens packed", mask=_packed_mask(1, seq, 1, (seq // 3, seq - seq // 3)))


def test_unsupported_calls_stay_unfused():
    """A row length torch's kernels reach off the reproduced forms, fp32 weights and an unmasked bidirectional call run
    the unfused ops."""
    for seq in (1030, 24):
        inputs = _gemma_inputs(1, seq, dim=64)
        assert _fused_calls(lambda inputs=inputs: _run(*inputs)) == 0, seq
    q, projection, _, _ = _gemma_inputs(1, 256, dim=64)
    for args in (
        (q.float(), projection.float(), projection.float(), None, 1.0, True),
        (q, projection, projection, None, 1.0, False),
    ):
        assert _fused_calls(lambda args=args: sdpa_flex_sliding._matmul_global_attention(*args)) == 0, args[0].dtype


def test_saved_bytes_and_peak_memory():
    """The fused call saves the budget's six bytes per score, as the unfused one does, and peaks no higher: the fp32
    scores turn into the saved probabilities in place."""
    batch, seq = 1, 2048
    q, projection, weight, grad = _gemma_inputs(batch, seq)
    # Both require grad, so the value GEMM saves the bf16 weights.
    key = _rms_normed(projection, weight).detach().requires_grad_()
    value = _rms_normed(projection).detach().requires_grad_()
    scores = batch * HEADS * seq * seq
    peaks = {}
    for unfused in (False, True):
        saved = {}

        def pack(tensor, saved=saved):
            saved[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
            return tensor

        q.grad = key.grad = value.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        with patch.dict(os.environ, UNFUSED if unfused else {}):
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                out = sdpa_flex_sliding._matmul_global_attention(q, key, value, None, 1.0, True)
            out.backward(grad)
        torch.cuda.synchronize()
        peaks[unfused] = torch.cuda.max_memory_allocated() - start
        score_sized = sum(nbytes for nbytes in saved.values() if nbytes >= scores)
        assert score_sized == sdpa_flex_sliding._SAVED_BYTES_PER_SCORE * scores, (unfused, score_sized / scores)
        del out
    assert peaks[False] <= peaks[True], f"fused peak {peaks[False] / 2**30:.2f} GiB > {peaks[True] / 2**30:.2f} GiB"
    print(
        f"peak per call (fwd+bwd, 2k x1): fused {peaks[False] / 2**30:.3f} GiB, unfused {peaks[True] / 2**30:.3f} GiB"
    )


def test_the_self_check_passes_on_this_gpu():
    device = torch.device("cuda")
    for scale in (1.0, DIM**-0.5):
        assert score_softmax.find_score_softmax_mismatch(device, scale) is None, scale


def test_a_wrong_kernel_fails_the_self_check():
    device = torch.device("cuda")
    real_forward, real_backward = score_softmax.score_softmax_forward, score_softmax.score_softmax_backward

    def forward_off_by_one(*args):
        weights = real_forward(*args)
        _bits(weights).view(-1)[-1] ^= 1
        return weights

    def backward_off_by_one(*args):
        grad = real_backward(*args)
        _bits(grad).view(-1)[7] ^= 1
        return grad

    with patch.object(score_softmax, "score_softmax_forward", forward_off_by_one):
        assert score_softmax.find_score_softmax_mismatch(device, 1.0) == "96-key causal weights"
    with patch.object(score_softmax, "score_softmax_backward", backward_off_by_one):
        assert score_softmax.find_score_softmax_mismatch(device, 1.0) == "96-key causal score gradient"


def test_no_compile_after_the_self_check():
    """The self-check runs every kernel form, so no row length, batch or mask compiles another binary."""
    device = torch.device("cuda")
    score_softmax.find_score_softmax_mismatch(device, 1.0)
    kernels = (score_softmax._softmax_forward_kernel, score_softmax._softmax_backward_kernel)

    def binaries() -> int:
        return sum(len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels)

    before = binaries()
    for batch, seq in ((1, 1000), (3, 2048), (2, 1100), (1, 3000)):
        inputs = _gemma_inputs(batch, seq, dim=64, seed=seq)
        _run(*inputs)
        _run(*inputs, mask=_packed_mask(batch, seq, 1, (seq // 2, seq - seq // 2)))
    assert binaries() == before, (before, binaries())


@gpu_test_main(exact_world_size=1, prefix="score_softmax", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "the_self_check_passes_on_this_gpu", test_the_self_check_passes_on_this_gpu)
    record_check(
        checks, "gemma4_global_layers_are_unfused_bit_for_bit", test_gemma4_global_layers_are_unfused_bit_for_bit
    )
    record_check(
        checks, "masked_and_scaled_calls_are_unfused_bit_for_bit", test_masked_and_scaled_calls_are_unfused_bit_for_bit
    )
    record_check(checks, "unsupported_calls_stay_unfused", test_unsupported_calls_stay_unfused)
    record_check(checks, "saved_bytes_and_peak_memory", test_saved_bytes_and_peak_memory)
    record_check(checks, "a_wrong_kernel_fails_the_self_check", test_a_wrong_kernel_fails_the_self_check)
    record_check(checks, "no_compile_after_the_self_check", test_no_compile_after_the_self_check)
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
