#!/usr/bin/env python
"""The RMSNorm weight-gradient kernel against torch's fused RMSNorm backward, raw bits: at Gemma 4 26B-A4B's head-norm
and sandwich-norm shapes at 1k, 4k and 16k tokens and on adversarial rows (signed zeros, extreme and non-finite values,
partial tiles), in bf16, fp16 and the fp32 of an upcast weight; in fp32 before any rounding hides a chain's order;
through the head-norm and sandwich kernels that call it; routed only where torch runs its single-pass kernel; a wrong
kernel failing the self-check; repeated and side-stream launches; and no binary a step selects past the warm-up."""

from unittest.mock import patch

import torch

from halo.kernels import rms_norm_weight_grad as wg
from halo.kernels.head_norm_rotary import head_rms_norm_rotary
from halo.kernels.rms_norm_weight_grad import rms_norm_weight_grad, warm_rms_norm_weight_grad
from halo.kernels.sandwich_norms import attention_residual_norms, feed_forward_residual_norms
from tests.common.harness import gpu_test_main, record_check

_DEVICE = torch.device("cuda", torch.cuda.current_device())
_BF16 = torch.bfloat16
_RELEASE_WIDTH = 2816
# (rows, width) per call at 1k, 4k and 16k tokens: sliding queries 16 heads and keys 8 of 256, global queries 16 heads
# and keys 2 of 512, then the sandwich norms; past 65,536 rows torch splits the narrow norms' rows and keeps its own.
_HEAD_NORMS = ((16, 256), (8, 256), (16, 512), (2, 512))
_TOKENS = (1024, 4096, 16384)
_ROW_SHAPES = tuple((tokens * heads, width) for tokens in _TOKENS for heads, width in _HEAD_NORMS) + tuple(
    (tokens, _RELEASE_WIDTH) for tokens in _TOKENS
)
# Partial tiles, one tile, torch's split boundary and widths off the release's.
_EDGE_SHAPES = ((256, 256), (257, 256), (4097, _RELEASE_WIDTH), (65535, 256), (65536, 512), (1000, 64), (4096, 96))
_KINDS = ("normal", "scaled", "signed_zeros", "extreme", "non_finite")


def _rows(rows: int, width: int, kind: str, dtype: torch.dtype, seed: int = 0):
    """A norm's output gradient, its input and rstd."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    grad, x = randn(rows, width), randn(rows, width)
    if kind == "scaled":
        grad = grad * 10 ** (2 * randn(rows, 1))
        x = x * 10 ** (0.5 * randn(width))
    elif kind == "signed_zeros":
        grad = torch.where(torch.rand(rows, width, device="cuda", generator=generator) < 0.97, -0.0, grad)
    elif kind == "extreme":
        grad, x = grad * 1e30, x * 1e-30
    elif kind == "non_finite":
        grad[0, :5], grad[3, :3] = float("inf"), float("nan")
    rstd = 3 * torch.rand(rows, device="cuda", generator=generator) + 0.01
    return grad.to(dtype), x.to(dtype), rstd


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _torch_weight_grad(grad, x, rstd, weight):
    compute = x.dtype if weight.dtype == x.dtype else torch.float32
    width = weight.numel()
    _, want = torch.ops.aten._fused_rms_norm_backward(
        grad.view(-1, width).to(compute), x.view(-1, width).to(compute), [width], rstd.view(-1, 1),
        weight.to(compute), [False, True],
    )  # fmt: skip
    return want.to(weight.dtype)


def _admit(widths, dtypes) -> None:
    for width in widths:
        for dtype in dtypes:
            warm_rms_norm_weight_grad(_DEVICE, dtype, dtype, width)
            assert (_DEVICE, dtype, width) in wg._verified_forms or width % 32, (dtype, width)


def _assert_routed_and_exact(grad, x, rstd, weight, label: str) -> None:
    width = weight.numel()
    compute = x.dtype if weight.dtype == x.dtype else torch.float32
    rows = grad.numel() // width
    routed = wg._takes_kernel(grad.view(-1, width).to(compute), x.view(-1, width).to(compute), width)
    expected = width % 32 == 0 and rows >= 256 and not (rows > 65536 and width // 32 < wg._half_the_gpu(_DEVICE))
    assert routed == expected, (label, routed)
    got = rms_norm_weight_grad(grad, x, rstd, weight, width)
    differ = int((_bits(got) != _bits(_torch_weight_grad(grad, x, rstd, weight))).sum())
    assert differ == 0, f"{label}: {differ} of {width} differ"


def test_bits_match_torch_at_the_rows_shapes():
    _admit((64, 96, 256, 512, _RELEASE_WIDTH), (_BF16,))
    for rows, width in _ROW_SHAPES + _EDGE_SHAPES:
        weight = torch.ones(width, device="cuda", dtype=_BF16)
        for kind in _KINDS:
            _assert_routed_and_exact(*_rows(rows, width, kind, _BF16), weight, f"{rows}x{width} {kind}")


def test_other_dtypes_match_torch():
    """fp16, and bf16 rows under an fp32 weight, which take fp32 copies as Gemma's casting does."""
    _admit((256, _RELEASE_WIDTH), (torch.float16, torch.float32))
    for rows, width in ((16384, 256), (4096, _RELEASE_WIDTH), (4097, 256)):
        for dtype, weight_dtype in ((torch.float16, torch.float16), (_BF16, torch.float32)):
            weight = torch.ones(width, device="cuda", dtype=weight_dtype)
            for kind in ("normal", "scaled"):
                grad, x, rstd = _rows(rows, width, kind, dtype)
                _assert_routed_and_exact(grad, x, rstd, weight, f"{rows}x{width} {dtype} {weight_dtype} {kind}")


def _sum_in_row_order(grad, x, rstd, width):
    return (grad.float() * x.float() * rstd[:, None]).sum(0).to(x.dtype)


def test_fp32_sums_are_torchs_before_rounding():
    """bf16 rows upcast hold every chain's fp32 sum and the tree to torch's own, which the bf16 rounding mostly hides;
    a plain sum over the rows, the negative control, differs."""
    _admit((256, 512, _RELEASE_WIDTH), (torch.float32,))
    for rows, width in _ROW_SHAPES + _EDGE_SHAPES[:5]:
        if not wg._takes_kernel(*(t.float() for t in _rows(rows, width, "normal", _BF16)[:2]), width):
            continue
        for kind in ("normal", "scaled", "signed_zeros"):
            grad, x, rstd = (t.float() for t in _rows(rows, width, kind, _BF16))
            want = _torch_weight_grad(grad, x, rstd, torch.ones(width, device="cuda"))
            assert torch.equal(_bits(wg._weight_grad(grad, x, rstd, width)), _bits(want)), (rows, width, kind)
            control = int((_bits(_sum_in_row_order(grad, x, rstd, width)) != _bits(want)).sum())
            assert control, (rows, width, kind)


def test_the_callers_weight_gradients_are_torchs():
    """The head-norm kernel's rstd and row order, and every sandwich norm's weight gradient, the post-attention norm's
    included, give torch's bits with the kernel routed."""
    _admit((256, _RELEASE_WIDTH), (_BF16,))
    generator = torch.Generator(device="cuda").manual_seed(3)

    def leaf(*shape):
        return torch.randn(*shape, device="cuda", generator=generator).to(_BF16).requires_grad_()

    def run(admitted: bool):
        saved = set(wg._verified_forms)
        if not admitted:
            wg._verified_forms.clear()
        try:
            out = head_rms_norm_rotary(x, 256, 1e-6, weight, cos, sin)
            heads = torch.autograd.grad(out, weight, head_cotangent)
            sides = attention_residual_norms(attention, residual, sandwich_weights, (1e-6,) * 3)
            attention_side = torch.autograd.grad(sides, sandwich_weights, side_cotangents)
            ff = feed_forward_residual_norms(dense, experts, residual, sandwich_weights, (1e-6,) * 3, scalar)
            ff_side = torch.autograd.grad(ff, sandwich_weights, ff_cotangent)
        finally:
            wg._verified_forms |= saved
        return (*heads, *attention_side, *ff_side)

    for tokens in (1024, 4096):
        x, weight = leaf(1, tokens, 16 * 256), leaf(256)
        cos, sin = (torch.randn(1, tokens, 256, device="cuda", generator=generator).to(_BF16) for _ in range(2))
        head_cotangent = torch.randn(1, 16, tokens, 256, device="cuda", generator=generator).to(_BF16)
        attention, residual, dense, experts = (leaf(1, tokens, _RELEASE_WIDTH) for _ in range(4))
        sandwich_weights = tuple((1 + 0.1 * leaf(_RELEASE_WIDTH)).detach().requires_grad_() for _ in range(3))
        side_cotangents = [torch.randn(1, tokens, _RELEASE_WIDTH, device="cuda", generator=generator).to(_BF16)]
        side_cotangents += [side_cotangents[0].view(tokens, _RELEASE_WIDTH).clone(), side_cotangents[0].clone()]
        side_cotangents += [side_cotangents[1].clone()]
        ff_cotangent = side_cotangents[0].clone()
        scalar = torch.full((1,), 0.7, device="cuda", dtype=_BF16)
        got, want = run(admitted=True), run(admitted=False)
        for index, (a, b) in enumerate(zip(got, want, strict=True)):
            assert torch.equal(_bits(a), _bits(b)), (tokens, index)


def test_a_wrong_kernel_fails_the_self_check():
    """A kernel summing in row order passes the fp32 bits of no probe: the form stays on torch's kernel."""
    width = 384
    wg._verified_forms.discard((_DEVICE, _BF16, width))
    with patch.object(wg, "_weight_grad", lambda grad, x, rstd, w: _sum_in_row_order(grad, x, rstd.view(-1), w)):
        assert wg._kernel_mismatch(_DEVICE, _BF16, width) is not None
        warm_rms_norm_weight_grad(_DEVICE, _BF16, _BF16, width)
    assert (_DEVICE, _BF16, width) not in wg._verified_forms
    warm_rms_norm_weight_grad(_DEVICE, _BF16, _BF16, width)
    assert (_DEVICE, _BF16, width) in wg._verified_forms


def test_repeated_and_side_stream_launches_stay_exact():
    """A narrow norm's arrival counters return to zero after every launch, on each stream."""
    _admit((256,), (_BF16,))
    grad, x, rstd = _rows(16384, 256, "scaled", _BF16)
    weight = torch.ones(256, device="cuda", dtype=_BF16)
    want = _bits(_torch_weight_grad(grad, x, rstd, weight))
    side = torch.cuda.Stream()
    for stream in (torch.cuda.current_stream(), side):
        with torch.cuda.stream(stream):
            got = [rms_norm_weight_grad(grad, x, rstd, weight, 256) for _ in range(50)]
        stream.synchronize()
        assert all(torch.equal(_bits(g), want) for g in got)
        assert not wg._tile_counters[stream].any()


def _compiled_binaries() -> int:
    caches = wg._weight_grad_kernel.device_caches.get(torch.cuda.current_device())
    return len(caches[0]) if caches else 0


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """Any row count, partial tile and rstd off 16-byte alignment (a sandwich norm's second rstd row) selects a binary
    the warm-up built; a row base off the alignment runs torch's kernel."""
    wg._weight_grad_kernel.device_caches.clear()
    wg._verified_forms.clear()
    _admit((256, 512, _RELEASE_WIDTH), (_BF16,))
    warm = _compiled_binaries()
    assert warm, warm
    for width in (256, 512, _RELEASE_WIDTH):
        weight = torch.ones(width, device="cuda", dtype=_BF16)
        for rows in (256, 257, 1001, 4096, 16384, 65536):
            grad, x, _ = _rows(rows, width, "normal", _BF16)
            rstd = (3 * torch.rand(3, rows, device="cuda") + 0.01)[1]
            _assert_routed_and_exact(grad, x, rstd, weight, f"{rows}x{width}")
            shifted = torch.empty(rows * width + 1, device="cuda", dtype=_BF16)[1:].view(rows, width).copy_(x)
            assert not wg._takes_kernel(grad, shifted, width)
            got = rms_norm_weight_grad(grad, shifted, rstd, weight, width)
            assert torch.equal(_bits(got), _bits(_torch_weight_grad(grad, x, rstd, weight))), (rows, width)
    assert _compiled_binaries() == warm, "a step compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="rms_norm_weight_grad", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bits_match_torch_at_the_rows_shapes", test_bits_match_torch_at_the_rows_shapes)
    record_check(checks, "other_dtypes_match_torch", test_other_dtypes_match_torch)
    record_check(checks, "fp32_sums_are_torchs_before_rounding", test_fp32_sums_are_torchs_before_rounding)
    record_check(checks, "the_callers_weight_gradients_are_torchs", test_the_callers_weight_gradients_are_torchs)
    record_check(checks, "a_wrong_kernel_fails_the_self_check", test_a_wrong_kernel_fails_the_self_check)
    record_check(
        checks, "repeated_and_side_stream_launches_stay_exact", test_repeated_and_side_stream_launches_stay_exact
    )
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
