"""Triton kernels for the sandwich RMSNorms around a Gemma 4 MoE decoder layer's residual adds, bit for bit what torch's
fused ``F.rms_norm`` in Gemma's casting and upstream's adds compute: after attention, the post-attention norm, the
residual add and the two pre-feed-forward norms in one read; after the feed-forward, its three post norms, the branch
sum, the residual add and the layer scalar; and the router's weightless norm, scale and scalar. Each row reduction keeps
torch's thread order, each gradient sum autograd's, with one compile per width and dtype."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.rms_norm_weight_grad import rms_norm_weight_grad, warm_rms_norm_weight_grad

# torch's RMSNorm kernels give a row 128 threads of 4 consecutive elements each, striding 512 elements per step.
_ROW_THREADS = 128
_THREAD_ELEMENTS = 4
_NUM_WARPS = 4
# torch takes its vectorized RMSNorm kernel, the arithmetic these reproduce, only on rows this many elements wide apart
# whose buffers sit on a multiple of this many elements.
_VECTOR = 4
# Pointer alignment Triton specializes on: every tensor a kernel reads or writes starts on it, so one binary serves all.
_SPECIALIZED_ALIGNMENT = 16


@triton.jit
def _chunk(rows, k, rows_total, WIDTH: tl.constexpr):
    """Offsets, mask and columns of step ``k`` of each row as ``[rows, thread, element]``: thread ``t`` holds the four
    consecutive elements from ``512 * k + 4 * t``, as in torch's kernels."""
    cols = k * 512 + tl.arange(0, 128)[:, None] * 4 + tl.arange(0, 4)[None, :]
    offsets = rows[:, None, None].to(tl.int64) * WIDTH + cols[None, :, :]
    mask = (rows[:, None, None] < rows_total) & (cols[None, :, :] < WIDTH)
    return offsets, mask, cols[None, :, :]


@triton.jit
def _load(ptr, offsets, mask):
    return tl.load(ptr + offsets, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _rounded(x, dtype: tl.constexpr):
    return x.to(dtype).to(tl.float32)


@triton.jit
def _chain(acc, a, b, ROWS: tl.constexpr):
    """``acc`` plus ``a * b`` over each thread's four elements in order, each step one fused multiply-add, as nvcc
    contracts torch's per-thread accumulation."""
    a_even, a_odd = tl.split(tl.reshape(a, (ROWS, 128, 2, 2)))
    b_even, b_odd = tl.split(tl.reshape(b, (ROWS, 128, 2, 2)))
    a0, a2 = tl.split(a_even)
    a1, a3 = tl.split(a_odd)
    b0, b2 = tl.split(b_even)
    b1, b3 = tl.split(b_odd)
    acc = tl.fma(a0, b0, acc)
    acc = tl.fma(a1, b1, acc)
    acc = tl.fma(a2, b2, acc)
    return tl.fma(a3, b3, acc)


@triton.jit
def _block_sum(acc, ROWS: tl.constexpr):
    """torch's block reduction of the 128 per-thread partials of each row: a shuffle-down tree in each warp, then
    ``(w0 + w2) + (w1 + w3)``. Every 2-wide sum is one addition."""
    acc = tl.sum(tl.reshape(acc, (ROWS, 4, 2, 16)), axis=2)
    acc = tl.sum(tl.reshape(acc, (ROWS, 4, 2, 8)), axis=2)
    acc = tl.sum(tl.reshape(acc, (ROWS, 4, 2, 4)), axis=2)
    acc = tl.sum(tl.reshape(acc, (ROWS, 4, 2, 2)), axis=2)
    acc = tl.sum(tl.reshape(acc, (ROWS, 4, 2)), axis=2)
    acc = tl.sum(tl.reshape(acc, (ROWS, 2, 2)), axis=1)
    return tl.sum(acc, axis=1)


@triton.jit
def _rstd(acc, eps, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    """``rsqrt(sum / N + eps)`` of the per-thread partial sums of squares, torch's division rounded to nearest."""
    mean = tl.math.div_rn(_block_sum(acc, ROWS), tl.full((ROWS,), WIDTH, tl.float32))
    return tl.rsqrt(mean + eps)


@triton.jit
def _normed(x, weight, rstd):
    return weight * (rstd[:, None, None] * x)


@triton.jit
def _stats(acc, grad, weight, x, rstd, ROWS: tl.constexpr):
    """torch's backward row sum ``sum(((dy * w) * x) * rstd)``, accumulated per thread."""
    return _chain(acc, (grad * weight) * x, tl.broadcast_to(rstd[:, None, None], (ROWS, 128, 4)), ROWS)


@triton.jit
def _input_grad(grad, weight, x, rstd, stats, inv_width, WIDTH: tl.constexpr):
    """torch's RMSNorm input gradient ``(N * w * dy - x * rstd * stats) * (1 / N) * rstd``; nvcc contracts the first
    product into the subtraction."""
    rstd = rstd[:, None, None]
    return tl.fma(WIDTH * weight, grad, -((x * rstd) * stats[:, None, None])) * (inv_width * rstd)


@triton.jit
def _weightless_input_grad(grad, x, rstd, stats, inv_width, WIDTH: tl.constexpr):
    """torch's input gradient of a weightless RMSNorm, ``(N * dy - x * rstd * stats) * (1 / N) * rstd``, the first
    product contracted into the subtraction. A multiply negates the subtrahend: Triton's unary minus is ``0 - x``,
    which turns ``-0.0`` positive."""
    rstd = rstd[:, None, None]
    return tl.fma(WIDTH * 1.0, grad, ((x * rstd) * stats[:, None, None]) * -1.0) * (inv_width * rstd)


@triton.jit
def _post_attention_residual(attention_ptr, residual_ptr, weight, offsets, mask, rstd, dtype: tl.constexpr):
    normed = _rounded(_normed(_load(attention_ptr, offsets, mask), weight, rstd), dtype)
    return _rounded(_load(residual_ptr, offsets, mask) + normed, dtype)


@triton.jit(do_not_specialize=["rows_total"])
def _attention_residual_forward_kernel(
    attention_ptr, residual_ptr, post_weight_ptr, pre_weight_ptr, experts_weight_ptr,
    residual_out_ptr, pre_out_ptr, experts_out_ptr, rstd_ptr,
    rows_total, post_eps, pre_eps, experts_eps,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # residual + post_norm(attention) rounds once per op; both pre-feed-forward norms read the sum, so their row
    # reductions are one, each with its own epsilon.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dtype = residual_out_ptr.dtype.element_ty
    acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, _cols = _chunk(rows, k, rows_total, WIDTH)
        attention = _load(attention_ptr, offsets, mask)
        acc = _chain(acc, attention, attention, ROWS)
    post_rstd = _rstd(acc, post_eps, WIDTH, ROWS)
    acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        post_weight = _load(post_weight_ptr, cols, cols < WIDTH)
        hidden = _post_attention_residual(attention_ptr, residual_ptr, post_weight, offsets, mask, post_rstd, dtype)
        tl.store(residual_out_ptr + offsets, hidden.to(dtype), mask=mask)
        acc = _chain(acc, hidden, hidden, ROWS)
    total = tl.math.div_rn(_block_sum(acc, ROWS), tl.full((ROWS,), WIDTH, tl.float32))
    pre_rstd = tl.rsqrt(total + pre_eps)
    experts_rstd = tl.rsqrt(total + experts_eps)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        post_weight = _load(post_weight_ptr, cols, weight_mask)
        hidden = _post_attention_residual(attention_ptr, residual_ptr, post_weight, offsets, mask, post_rstd, dtype)
        pre = _normed(hidden, _load(pre_weight_ptr, cols, weight_mask), pre_rstd)
        tl.store(pre_out_ptr + offsets, pre.to(dtype), mask=mask)
        experts = _normed(hidden, _load(experts_weight_ptr, cols, weight_mask), experts_rstd)
        tl.store(experts_out_ptr + offsets, experts.to(dtype), mask=mask)
    row_mask = rows < rows_total
    tl.store(rstd_ptr + rows, post_rstd, mask=row_mask)
    tl.store(rstd_ptr + rows_total + rows, pre_rstd, mask=row_mask)
    tl.store(rstd_ptr + 2 * rows_total + rows, experts_rstd, mask=row_mask)


@triton.jit(do_not_specialize=["rows_total"])
def _attention_residual_backward_kernel(
    residual_grad_ptr, router_grad_ptr, pre_grad_ptr, experts_grad_ptr, residual_ptr,
    pre_weight_ptr, experts_weight_ptr, rstd_ptr, grad_sum_ptr, rows_total,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # Autograd's sum into the residual: the residual add's gradient first, then the flat view's (the router norm's
    # input gradient plus the expert norm's), then the pre-feed-forward norm's, each sum rounded.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < rows_total
    dtype = grad_sum_ptr.dtype.element_ty
    pre_rstd = tl.load(rstd_ptr + rows_total + rows, mask=row_mask, other=1.0)
    experts_rstd = tl.load(rstd_ptr + 2 * rows_total + rows, mask=row_mask, other=1.0)
    pre_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    experts_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        hidden = _load(residual_ptr, offsets, mask)
        pre_weight = _load(pre_weight_ptr, cols, weight_mask)
        experts_weight = _load(experts_weight_ptr, cols, weight_mask)
        pre_acc = _stats(pre_acc, _load(pre_grad_ptr, offsets, mask), pre_weight, hidden, pre_rstd, ROWS)
        experts_acc = _stats(
            experts_acc, _load(experts_grad_ptr, offsets, mask), experts_weight, hidden, experts_rstd, ROWS
        )
    pre_stats = _block_sum(pre_acc, ROWS)
    experts_stats = _block_sum(experts_acc, ROWS)
    inv_width = tl.math.div_rn(tl.full((ROWS,), 1.0, tl.float32), tl.full((ROWS,), WIDTH, tl.float32))[:, None, None]
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        hidden = _load(residual_ptr, offsets, mask)
        pre_dx = _input_grad(
            _load(pre_grad_ptr, offsets, mask), _load(pre_weight_ptr, cols, weight_mask), hidden, pre_rstd,
            pre_stats, inv_width, WIDTH,
        )  # fmt: skip
        experts_dx = _input_grad(
            _load(experts_grad_ptr, offsets, mask), _load(experts_weight_ptr, cols, weight_mask), hidden,
            experts_rstd, experts_stats, inv_width, WIDTH,
        )  # fmt: skip
        through_view = _rounded(_load(router_grad_ptr, offsets, mask) + _rounded(experts_dx, dtype), dtype)
        total = _rounded(_load(residual_grad_ptr, offsets, mask) + through_view, dtype)
        total = total + _rounded(pre_dx, dtype)
        tl.store(grad_sum_ptr + offsets, total.to(dtype), mask=mask)


@triton.jit
def _branch_sum(
    dense_ptr, experts_ptr, dense_weight, experts_weight, offsets, mask, dense_rstd, experts_rstd, dtype: tl.constexpr
):
    dense = _rounded(_normed(_load(dense_ptr, offsets, mask), dense_weight, dense_rstd), dtype)
    experts = _rounded(_normed(_load(experts_ptr, offsets, mask), experts_weight, experts_rstd), dtype)
    return _rounded(dense + experts, dtype)


@triton.jit(do_not_specialize=["rows_total"])
def _feed_forward_residual_forward_kernel(
    dense_ptr, experts_ptr, residual_ptr, dense_weight_ptr, experts_weight_ptr, post_weight_ptr, scalar_ptr,
    out_ptr, rstd_ptr, rows_total, dense_eps, experts_eps, post_eps,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # out = (residual + post_norm(dense_norm(dense) + experts_norm(experts))) * layer_scalar, each op rounded.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dtype = out_ptr.dtype.element_ty
    dense_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    experts_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, _cols = _chunk(rows, k, rows_total, WIDTH)
        dense = _load(dense_ptr, offsets, mask)
        experts = _load(experts_ptr, offsets, mask)
        dense_acc = _chain(dense_acc, dense, dense, ROWS)
        experts_acc = _chain(experts_acc, experts, experts, ROWS)
    dense_rstd = _rstd(dense_acc, dense_eps, WIDTH, ROWS)
    experts_rstd = _rstd(experts_acc, experts_eps, WIDTH, ROWS)
    acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        branches = _branch_sum(
            dense_ptr, experts_ptr, _load(dense_weight_ptr, cols, weight_mask),
            _load(experts_weight_ptr, cols, weight_mask), offsets, mask, dense_rstd, experts_rstd, dtype,
        )  # fmt: skip
        acc = _chain(acc, branches, branches, ROWS)
    post_rstd = _rstd(acc, post_eps, WIDTH, ROWS)
    scalar = tl.load(scalar_ptr).to(tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        branches = _branch_sum(
            dense_ptr, experts_ptr, _load(dense_weight_ptr, cols, weight_mask),
            _load(experts_weight_ptr, cols, weight_mask), offsets, mask, dense_rstd, experts_rstd, dtype,
        )  # fmt: skip
        post = _rounded(_normed(branches, _load(post_weight_ptr, cols, weight_mask), post_rstd), dtype)
        hidden = _rounded(_load(residual_ptr, offsets, mask) + post, dtype)
        tl.store(out_ptr + offsets, (hidden * scalar).to(dtype), mask=mask)
    row_mask = rows < rows_total
    tl.store(rstd_ptr + rows, dense_rstd, mask=row_mask)
    tl.store(rstd_ptr + rows_total + rows, experts_rstd, mask=row_mask)
    tl.store(rstd_ptr + 2 * rows_total + rows, post_rstd, mask=row_mask)


@triton.jit(do_not_specialize=["rows_total"])
def _feed_forward_residual_backward_kernel(
    out_grad_ptr, dense_ptr, experts_ptr, dense_weight_ptr, experts_weight_ptr, post_weight_ptr, scalar_ptr, rstd_ptr,
    residual_grad_ptr, branches_ptr, branches_grad_ptr, dense_grad_ptr, experts_grad_ptr, rows_total,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # The residual's gradient is the scalar's product, rounded; both branches take the post norm's input gradient. The
    # branch sum and the gradients torch's weight-gradient kernel reads are written once; each pass recomputes the rest.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < rows_total
    dtype = residual_grad_ptr.dtype.element_ty
    dense_rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=1.0)
    experts_rstd = tl.load(rstd_ptr + rows_total + rows, mask=row_mask, other=1.0)
    post_rstd = tl.load(rstd_ptr + 2 * rows_total + rows, mask=row_mask, other=1.0)
    scalar = tl.load(scalar_ptr).to(tl.float32)
    inv_width = tl.math.div_rn(tl.full((ROWS,), 1.0, tl.float32), tl.full((ROWS,), WIDTH, tl.float32))[:, None, None]
    post_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        residual_grad = _rounded(_load(out_grad_ptr, offsets, mask) * scalar, dtype)
        branches = _branch_sum(
            dense_ptr, experts_ptr, _load(dense_weight_ptr, cols, weight_mask),
            _load(experts_weight_ptr, cols, weight_mask), offsets, mask, dense_rstd, experts_rstd, dtype,
        )  # fmt: skip
        tl.store(residual_grad_ptr + offsets, residual_grad.to(dtype), mask=mask)
        tl.store(branches_ptr + offsets, branches.to(dtype), mask=mask)
        post_acc = _stats(
            post_acc, residual_grad, _load(post_weight_ptr, cols, weight_mask), branches, post_rstd, ROWS
        )
    post_stats = _block_sum(post_acc, ROWS)
    dense_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    experts_acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        dense_weight = _load(dense_weight_ptr, cols, weight_mask)
        experts_weight = _load(experts_weight_ptr, cols, weight_mask)
        residual_grad = _rounded(_load(out_grad_ptr, offsets, mask) * scalar, dtype)
        branches = _branch_sum(
            dense_ptr, experts_ptr, dense_weight, experts_weight, offsets, mask, dense_rstd, experts_rstd, dtype
        )
        branches_grad = _rounded(
            _input_grad(
                residual_grad, _load(post_weight_ptr, cols, weight_mask), branches, post_rstd, post_stats,
                inv_width, WIDTH,
            ),
            dtype,
        )  # fmt: skip
        tl.store(branches_grad_ptr + offsets, branches_grad.to(dtype), mask=mask)
        dense_acc = _stats(dense_acc, branches_grad, dense_weight, _load(dense_ptr, offsets, mask), dense_rstd, ROWS)
        experts_acc = _stats(
            experts_acc, branches_grad, experts_weight, _load(experts_ptr, offsets, mask), experts_rstd, ROWS
        )
    dense_stats = _block_sum(dense_acc, ROWS)
    experts_stats = _block_sum(experts_acc, ROWS)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        weight_mask = cols < WIDTH
        dense_weight = _load(dense_weight_ptr, cols, weight_mask)
        experts_weight = _load(experts_weight_ptr, cols, weight_mask)
        residual_grad = _rounded(_load(out_grad_ptr, offsets, mask) * scalar, dtype)
        branches = _branch_sum(
            dense_ptr, experts_ptr, dense_weight, experts_weight, offsets, mask, dense_rstd, experts_rstd, dtype
        )
        branches_grad = _rounded(
            _input_grad(
                residual_grad, _load(post_weight_ptr, cols, weight_mask), branches, post_rstd, post_stats,
                inv_width, WIDTH,
            ),
            dtype,
        )  # fmt: skip
        dense_grad = _input_grad(
            branches_grad, dense_weight, _load(dense_ptr, offsets, mask), dense_rstd, dense_stats, inv_width, WIDTH
        )
        tl.store(dense_grad_ptr + offsets, dense_grad.to(dtype), mask=mask)
        experts_grad = _input_grad(
            branches_grad, experts_weight, _load(experts_ptr, offsets, mask), experts_rstd, experts_stats,
            inv_width, WIDTH,
        )  # fmt: skip
        tl.store(experts_grad_ptr + offsets, experts_grad.to(dtype), mask=mask)


@triton.jit(do_not_specialize=["rows_total"])
def _router_input_forward_kernel(
    x_ptr, scale_ptr, out_ptr, rstd_ptr, rows_total, eps, scalar,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # The weightless norm, the scale's product and the scalar's each round to x's dtype, as upstream's three ops do.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dtype = out_ptr.dtype.element_ty
    acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, _cols = _chunk(rows, k, rows_total, WIDTH)
        x = _load(x_ptr, offsets, mask)
        acc = _chain(acc, x, x, ROWS)
    rstd = _rstd(acc, eps, WIDTH, ROWS)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        normed = _rounded(rstd[:, None, None] * _load(x_ptr, offsets, mask), dtype)
        scaled = _rounded(normed * _load(scale_ptr, cols, cols < WIDTH), dtype)
        tl.store(out_ptr + offsets, (scaled * scalar).to(dtype), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=rows < rows_total)


@triton.jit
def _router_input_grads(grad_ptr, scale_ptr, offsets, mask, cols, scalar, dtype: tl.constexpr, WIDTH: tl.constexpr):
    """Autograd's gradients through the scalar and then the scale, each rounded: the scale product's left factor's and
    the norm output's."""
    scaled_grad = _rounded(_load(grad_ptr, offsets, mask) * scalar, dtype)
    return scaled_grad, _rounded(scaled_grad * _load(scale_ptr, cols, cols < WIDTH), dtype)


@triton.jit(do_not_specialize=["rows_total"])
def _router_input_backward_kernel(
    grad_ptr, x_ptr, scale_ptr, rstd_ptr, dx_ptr, scale_terms_ptr, rows_total, scalar,
    WIDTH: tl.constexpr, CHUNKS: tl.constexpr, ROWS: tl.constexpr, SCALE_GRAD: tl.constexpr,
):  # fmt: skip
    # SCALE_GRAD writes each row's rounded scale-gradient terms for autograd's own reduction over the rows.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    dtype = dx_ptr.dtype.element_ty
    rstd = tl.load(rstd_ptr + rows, mask=rows < rows_total, other=1.0)
    acc = tl.zeros((ROWS, 128), dtype=tl.float32)
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        scaled_grad, normed_grad = _router_input_grads(grad_ptr, scale_ptr, offsets, mask, cols, scalar, dtype, WIDTH)
        x = _load(x_ptr, offsets, mask)
        if SCALE_GRAD:
            normed = _rounded(rstd[:, None, None] * x, dtype)
            tl.store(scale_terms_ptr + offsets, (scaled_grad * normed).to(dtype), mask=mask)
        acc = _stats(acc, normed_grad, 1.0, x, rstd, ROWS)
    stats = _block_sum(acc, ROWS)
    inv_width = tl.math.div_rn(tl.full((ROWS,), 1.0, tl.float32), tl.full((ROWS,), WIDTH, tl.float32))[:, None, None]
    for k in tl.static_range(CHUNKS):
        offsets, mask, cols = _chunk(rows, k, rows_total, WIDTH)
        _scaled_grad, normed_grad = _router_input_grads(grad_ptr, scale_ptr, offsets, mask, cols, scalar, dtype, WIDTH)
        dx = _weightless_input_grad(normed_grad, _load(x_ptr, offsets, mask), rstd, stats, inv_width, WIDTH)
        tl.store(dx_ptr + offsets, dx.to(dtype), mask=mask)


def is_vectorizable(tensor: torch.Tensor) -> bool:
    """Whether torch's fused RMSNorm would take its vectorized kernel, the one these reproduce, on ``tensor``'s rows: it
    reads a contiguous copy of a strided input."""
    aligned = not tensor.is_contiguous() or tensor.data_ptr() % (_VECTOR * tensor.element_size()) == 0
    return tensor.shape[-1] % _VECTOR == 0 and aligned


def _specialized(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` contiguous on the alignment the compiled binary assumes; a copy changes no value."""
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % _SPECIALIZED_ALIGNMENT == 0 else tensor.clone()


def _launch(kernel, rows: int, width: int, *args, **flags) -> None:
    kernel[(rows,)](
        *args, WIDTH=width, CHUNKS=triton.cdiv(width, _ROW_THREADS * _THREAD_ELEMENTS), ROWS=1,
        num_warps=_NUM_WARPS, enable_fp_fusion=False, **flags,
    )  # fmt: skip


def _require_vectorizable(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if not is_vectorizable(tensor):
            raise ValueError(
                f"a [{', '.join(map(str, tensor.shape))}] tensor at address {tensor.data_ptr():#x} takes torch's "
                "unvectorized RMSNorm kernel, whose arithmetic these kernels do not reproduce: run upstream's ops on it"
            )


class _AttentionResidualNorms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, residual, post_weight, pre_weight, experts_weight, post_eps, pre_eps, experts_eps):
        _require_vectorizable(attention, post_weight, pre_weight, experts_weight)
        shape, width = residual.shape, residual.shape[-1]
        rows = residual.numel() // width
        attention, residual = _specialized(attention), _specialized(residual)
        weights = tuple(_specialized(weight) for weight in (post_weight, pre_weight, experts_weight))
        hidden = torch.empty(shape, device=residual.device, dtype=residual.dtype)
        pre, experts = torch.empty_like(hidden), torch.empty(rows, width, device=hidden.device, dtype=hidden.dtype)
        rstd = torch.empty(3, rows, device=hidden.device, dtype=torch.float32)
        _launch(
            _attention_residual_forward_kernel, rows, width, attention, residual, *weights, hidden, pre, experts, rstd,
            rows, post_eps, pre_eps, experts_eps,
        )  # fmt: skip
        ctx.save_for_backward(attention, hidden, *weights, rstd)
        return hidden, hidden.view(rows, width), pre, experts

    @staticmethod
    @once_differentiable
    def backward(ctx, residual_grad, router_grad, pre_grad, experts_grad):
        attention, hidden, post_weight, pre_weight, experts_weight, rstd = ctx.saved_tensors
        width = hidden.shape[-1]
        rows = hidden.numel() // width
        grads = tuple(_specialized(grad) for grad in (residual_grad, router_grad, pre_grad, experts_grad))
        grad_sum = torch.empty_like(hidden)
        _launch(
            _attention_residual_backward_kernel, rows, width, *grads, hidden, pre_weight, experts_weight, rstd,
            grad_sum, rows,
        )  # fmt: skip
        # The post-attention norm's backward is torch's own over the summed gradient, as upstream's add hands it on.
        attention_grad, _ = torch.ops.aten._fused_rms_norm_backward(
            grad_sum, attention, [width], rstd[0].view(-1, 1), post_weight, [True, False]
        )
        post_weight_grad = pre_weight_grad = experts_weight_grad = None
        if ctx.needs_input_grad[2]:
            post_weight_grad = rms_norm_weight_grad(grad_sum, attention, rstd[0], post_weight, width)
        if ctx.needs_input_grad[3]:
            pre_weight_grad = rms_norm_weight_grad(grads[2], hidden, rstd[1], pre_weight, width)
        if ctx.needs_input_grad[4]:
            experts_weight_grad = rms_norm_weight_grad(grads[3], hidden, rstd[2], experts_weight, width)
        return attention_grad, grad_sum, post_weight_grad, pre_weight_grad, experts_weight_grad, None, None, None


class _FeedForwardResidualNorms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dense, experts, residual, dense_weight, experts_weight, post_weight, layer_scalar, *eps):
        _require_vectorizable(dense, experts, dense_weight, experts_weight, post_weight)
        shape, width = residual.shape, residual.shape[-1]
        rows = residual.numel() // width
        dense, experts, residual = (_specialized(t) for t in (dense, experts, residual))
        weights = tuple(_specialized(weight) for weight in (dense_weight, experts_weight, post_weight))
        scalar = _specialized(layer_scalar)
        out = torch.empty(shape, device=residual.device, dtype=residual.dtype)
        rstd = torch.empty(3, rows, device=out.device, dtype=torch.float32)
        _launch(
            _feed_forward_residual_forward_kernel, rows, width, dense, experts, residual, *weights, scalar, out,
            rstd, rows, *eps,
        )  # fmt: skip
        ctx.save_for_backward(dense, experts, *weights, scalar, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, out_grad):
        dense, experts, dense_weight, experts_weight, post_weight, layer_scalar, rstd = ctx.saved_tensors
        width = dense.shape[-1]
        rows = dense.numel() // width
        residual_grad, branches, branches_grad, dense_grad, experts_grad = (torch.empty_like(dense) for _ in range(5))
        _launch(
            _feed_forward_residual_backward_kernel, rows, width, _specialized(out_grad), dense, experts, dense_weight,
            experts_weight, post_weight, layer_scalar, rstd, residual_grad, branches, branches_grad, dense_grad,
            experts_grad, rows,
        )  # fmt: skip
        weight_grads = [None, None, None]
        for index, (grad, x, weight) in enumerate(
            ((branches_grad, dense, dense_weight), (branches_grad, experts, experts_weight), (residual_grad, branches,
             post_weight))
        ):  # fmt: skip
            if ctx.needs_input_grad[3 + index]:
                weight_grads[index] = rms_norm_weight_grad(grad, x, rstd[index], weight, width)
        shape = out_grad.shape
        return (
            dense_grad.view(shape), experts_grad.view(experts.shape), residual_grad.view(shape), *weight_grads,
            None, None, None, None,
        )  # fmt: skip


class _RouterInputNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, scalar, eps):
        _require_vectorizable(x, scale)
        width = x.shape[-1]
        rows = x.numel() // width
        x, scale = _specialized(x), _specialized(scale)
        out = torch.empty_like(x)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        _launch(_router_input_forward_kernel, rows, width, x, scale, out, rstd, rows, eps, scalar)
        ctx.save_for_backward(x, scale, rstd)
        ctx.scalar = scalar
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, scale, rstd = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        scale_grad = ctx.needs_input_grad[1]
        dx = torch.empty_like(x)
        scale_terms = torch.empty_like(x) if scale_grad else dx
        _launch(
            _router_input_backward_kernel, rows, width, _specialized(grad), x, scale, rstd, dx, scale_terms, rows,
            ctx.scalar, SCALE_GRAD=scale_grad,
        )  # fmt: skip
        return dx, scale_terms.sum_to_size(scale.shape) if scale_grad else None, None, None


def attention_residual_norms(
    attention: torch.Tensor,
    residual: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: tuple[float, float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``hidden = residual + post(attention)``, then ``hidden``, its ``[rows, width]`` view, ``pre(hidden)`` and
    ``experts(hidden)`` flat, for the post-attention, pre-feed-forward and expert pre norms' ``weights`` and ``eps``.
    The view is the router's input: its gradient joins the sum autograd builds for ``hidden`` where upstream's does."""
    return _AttentionResidualNorms.apply(attention, residual, *weights, *eps)


def feed_forward_residual_norms(
    dense: torch.Tensor,
    experts: torch.Tensor,
    residual: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: tuple[float, float, float],
    layer_scalar: torch.Tensor,
) -> torch.Tensor:
    """``(residual + post(dense_norm(dense) + experts_norm(experts))) * layer_scalar`` for the dense, expert and outer
    post-feed-forward norms' ``weights`` and ``eps``; ``layer_scalar`` takes no gradient."""
    if layer_scalar.requires_grad:
        raise ValueError("the layer scalar carries a gradient, which the fused feed-forward residual does not compute")
    return _FeedForwardResidualNorms.apply(dense, experts, residual, *weights, layer_scalar, *eps)


def router_input_norm(x: torch.Tensor, scale: torch.Tensor, scalar: float, eps: float) -> torch.Tensor:
    """``F.rms_norm(x, (width,), None, eps) * scale * scalar`` as upstream's Gemma 4 router computes it on torch's
    fused norm, each op rounded to ``x``'s dtype; ``scale`` is a ``[width]`` tensor in that dtype. The scale's gradient
    is autograd's own row sum of the rounded per-element products."""
    return _RouterInputNorm.apply(x, scale, scalar, eps)


def warm_sandwich_norm_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile both directions of both kernels at ``width`` in ``dtype`` and load the torch backward kernels they call,
    so no step compiles or loads one. Rank-local."""
    rows = torch.zeros(1, 2, width, device=device, dtype=dtype, requires_grad=True)
    weights = tuple(torch.ones(width, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    outputs = attention_residual_norms(rows, rows, weights, (1e-6,) * 3)
    torch.autograd.grad(outputs, (rows, *weights), [torch.ones_like(output) for output in outputs])
    scalar = torch.ones(1, device=device, dtype=dtype)
    out = feed_forward_residual_norms(rows, rows.view(2, width), rows, weights, (1e-6,) * 3, scalar)
    torch.autograd.grad(out, (rows, *weights), torch.ones_like(out))
    warm_rms_norm_weight_grad(device, dtype, dtype, width)


def warm_router_input_norm_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the router input norm at ``width`` in ``dtype`` and its backward with and without the scale's gradient.
    Rank-local."""
    rows = torch.zeros(1, 2, width, device=device, dtype=dtype, requires_grad=True)
    for scale_grad in (True, False):
        scale = torch.ones(width, device=device, dtype=dtype, requires_grad=scale_grad)
        out = router_input_norm(rows, scale, 1.0, 1e-6)
        torch.autograd.grad(out, (rows, scale) if scale_grad else (rows,), torch.ones_like(out))
