"""Triton kernels for a per-head RMSNorm followed by the rotary embedding, as Gemma 4's attention applies them to its
query and key projections (and the weightless norm to its values): one read of the projection, written head-major, bit
for bit what torch's fused ``F.rms_norm`` in Gemma's casting and upstream's rotary compute, every rounding and reduction
order included; the weight gradient is torch's own kernel. Sizes and strides are runtime arguments: one compile per head
width, dtype and flag set serves every batch and sequence length."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements of one head-row tile a program holds per load; sets the tokens a program takes per step.
_TILE_ELEMENTS = 1024
_NUM_WARPS = 4
# Heads one program walks, reading each token's rotary tables once for all of them.
_HEAD_GROUP = 2
# torch's RMSNorm kernels reduce a row over up to four warps of 32 threads, each holding 4 consecutive elements.
_WARP_ELEMENTS = 128
_ROW_WARPS = (1, 2, 4)
# A row count for each tile shape and grid alignment torch's weight-gradient kernel picks: it switches at 64, 128 and
# 256 rows, splits the rows past 65,536 and aligns its grid to its tile, each a kernel of its own to load at warm-up.
_WEIGHT_GRAD_WARM_ROWS = (8, 9, 64, 65, 128, 129, 256, 257, 65792, 65793)

_SIZES = (
    "heads",
    "seq",
    "x_batch_stride",
    "x_seq_stride",
    "cos_batch_stride",
    "cos_seq_stride",
    "out_batch_stride",
    "out_head_stride",
    "out_seq_stride",
    "values_batch_stride",
    "values_head_stride",
    "values_seq_stride",
)


class HeadNormLaunch(NamedTuple):
    """One compiled form of the kernels: the projection's dtype, the norm weight's (``None``: a weightless norm), the
    rotary tables' (``None``: no rotary), the head width and whether the values come out of the same read."""

    dtype: torch.dtype
    weight_dtype: torch.dtype | None
    table_dtype: torch.dtype | None
    head_dim: int
    emit_values: bool


@triton.jit
def _row_offsets(batch, s, head, batch_stride, seq_stride, head_stride):
    return batch * batch_stride + s.to(tl.int64) * seq_stride + head * head_stride


@triton.jit
def _rounded(x, dtype: tl.constexpr):
    return x.to(dtype).to(tl.float32)


@triton.jit
def _torch_row_sum(a, b, BLOCK_T: tl.constexpr, ROW_WARPS: tl.constexpr):
    """``sum(a * b)`` over each row of a ``[BLOCK_T, 128 * ROW_WARPS]`` tile in torch's RMSNorm order: each thread
    chains fused multiply-adds over its 4 consecutive elements, a shuffle-down tree sums each warp's 32 lanes, and the
    warps pair up, ``(w0 + w2) + (w1 + w3)``. Every 2-wide sum below is one addition."""
    a_even, a_odd = tl.split(tl.reshape(a, (BLOCK_T, ROW_WARPS * 32, 2, 2)))
    b_even, b_odd = tl.split(tl.reshape(b, (BLOCK_T, ROW_WARPS * 32, 2, 2)))
    a0, a2 = tl.split(a_even)
    a1, a3 = tl.split(a_odd)
    b0, b2 = tl.split(b_even)
    b1, b3 = tl.split(b_odd)
    acc = a0 * b0
    acc = tl.fma(a1, b1, acc)
    acc = tl.fma(a2, b2, acc)
    acc = tl.fma(a3, b3, acc)
    acc = tl.sum(tl.reshape(acc, (BLOCK_T, ROW_WARPS, 2, 16)), axis=2)
    acc = tl.sum(tl.reshape(acc, (BLOCK_T, ROW_WARPS, 2, 8)), axis=2)
    acc = tl.sum(tl.reshape(acc, (BLOCK_T, ROW_WARPS, 2, 4)), axis=2)
    acc = tl.sum(tl.reshape(acc, (BLOCK_T, ROW_WARPS, 2, 2)), axis=2)
    acc = tl.sum(tl.reshape(acc, (BLOCK_T, ROW_WARPS, 2)), axis=2)
    if ROW_WARPS == 4:
        acc = tl.sum(tl.reshape(acc, (BLOCK_T, 2, 2)), axis=1)
    return tl.sum(acc, axis=1)


@triton.jit
def _torch_norm_input_grad(dy, gamma, x, rstd, BLOCK_T: tl.constexpr, HEAD_DIM: tl.constexpr, ROW_WARPS: tl.constexpr):
    """torch's RMSNorm input gradient, ``(N * w * dy - x * rstd * sum(dy * w * x * rstd)) * rstd / N``, in its operation
    order and fused multiply-adds; ``gamma`` is ``1.0`` for a weightless norm."""
    stats = _torch_row_sum((dy * gamma) * x, tl.broadcast_to(rstd, (BLOCK_T, HEAD_DIM)), BLOCK_T, ROW_WARPS)[:, None]
    # nvcc contracts torch's first product into the subtraction: fma(N * w, dy, -(x * rstd * stats)).
    grad = tl.fma(HEAD_DIM * gamma, dy, -((x * rstd) * stats))
    return grad * ((1.0 / HEAD_DIM) * rstd)


@triton.jit(do_not_specialize=_SIZES)
def _forward_kernel(
    x_ptr, weight_ptr, cos_ptr, sin_ptr, out_ptr, values_ptr,
    heads, seq, x_batch_stride, x_seq_stride, cos_batch_stride, cos_seq_stride,
    out_batch_stride, out_head_stride, out_seq_stride,
    values_batch_stride, values_head_stride, values_seq_stride,
    eps, values_eps,
    HEAD_DIM: tl.constexpr, ROW_WARPS: tl.constexpr, BLOCK_T: tl.constexpr, HEAD_GROUP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr, ROTATE: tl.constexpr, EMIT_VALUES: tl.constexpr,
):  # fmt: skip
    # The norm rounds to the projection's dtype; upstream's rotary rounds q * cos, rotate_half(q) * sin and their sum.
    batch = tl.program_id(2).to(tl.int64)
    s = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, HEAD_DIM)[None, :]
    partner = cols ^ (HEAD_DIM // 2)
    tile = (s < seq)[:, None] & (cols < HEAD_DIM)
    norm_dtype = x_ptr.dtype.element_ty
    out_dtype = out_ptr.dtype.element_ty
    if HAS_WEIGHT:
        w = tl.load(weight_ptr + cols).to(tl.float32)
        w_partner = tl.load(weight_ptr + partner).to(tl.float32)
    if ROTATE:
        rotary = _row_offsets(batch, s, 0, cos_batch_stride, cos_seq_stride, 0)[:, None]
        c = tl.load(cos_ptr + rotary + cols, mask=tile, other=0.0).to(tl.float32)
        sn = tl.load(sin_ptr + rotary + cols, mask=tile, other=0.0).to(tl.float32)
        sign = tl.where(cols < HEAD_DIM // 2, -1.0, 1.0)
    for i in range(HEAD_GROUP):
        head = tl.program_id(1) * HEAD_GROUP + i
        mask = tile & (head < heads)
        x_rows = _row_offsets(batch, s, head, x_batch_stride, x_seq_stride, HEAD_DIM)[:, None]
        x = tl.load(x_ptr + x_rows + cols, mask=mask, other=0.0).to(tl.float32)
        square_mean = _torch_row_sum(x, x, BLOCK_T, ROW_WARPS)[:, None] * (1.0 / HEAD_DIM)
        rstd = tl.rsqrt(square_mean + eps)
        normed = rstd * x
        if HAS_WEIGHT:
            normed = w * normed
        y = _rounded(normed, norm_dtype)
        if ROTATE:
            partner_normed = rstd * tl.load(x_ptr + x_rows + partner, mask=mask, other=0.0).to(tl.float32)
            if HAS_WEIGHT:
                partner_normed = w_partner * partner_normed
            partner_normed = _rounded(partner_normed, norm_dtype)
            y = _rounded(y * c, out_dtype) + sign * _rounded(partner_normed * sn, out_dtype)
        out_rows = _row_offsets(batch, s, head, out_batch_stride, out_seq_stride, out_head_stride)[:, None]
        tl.store(out_ptr + out_rows + cols, y.to(out_dtype), mask=mask)
        if EMIT_VALUES:
            values_rstd = tl.rsqrt(square_mean + values_eps)
            values_rows = _row_offsets(batch, s, head, values_batch_stride, values_seq_stride, values_head_stride)
            tl.store(values_ptr + values_rows[:, None] + cols, (values_rstd * x).to(norm_dtype), mask=mask)


@triton.jit(do_not_specialize=_SIZES)
def _backward_kernel(
    x_ptr, weight_ptr, cos_ptr, sin_ptr, grad_ptr, values_grad_ptr, dx_ptr, normed_grad_ptr, rstd_ptr,
    heads, seq, x_batch_stride, x_seq_stride, cos_batch_stride, cos_seq_stride,
    out_batch_stride, out_head_stride, out_seq_stride,
    values_batch_stride, values_head_stride, values_seq_stride,
    eps, values_eps,
    HEAD_DIM: tl.constexpr, ROW_WARPS: tl.constexpr, BLOCK_T: tl.constexpr, HEAD_GROUP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr, ROTATE: tl.constexpr, EMIT_VALUES: tl.constexpr, WEIGHT_GRAD: tl.constexpr,
):  # fmt: skip
    # Autograd rounds g * cos and rotate_half^T(g * sin) to the norm's dtype and sums them there; two norms of one
    # projection (keys and values) each round their input gradient before the sum. WEIGHT_GRAD writes the norm's
    # output gradient and rstd for torch's weight-gradient kernel.
    batch = tl.program_id(2).to(tl.int64)
    s = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, HEAD_DIM)[None, :]
    partner = cols ^ (HEAD_DIM // 2)
    tile = (s < seq)[:, None] & (cols < HEAD_DIM)
    norm_dtype = x_ptr.dtype.element_ty
    gamma = 1.0
    if HAS_WEIGHT:
        gamma = tl.load(weight_ptr + cols).to(tl.float32)
    if ROTATE:
        rotary = _row_offsets(batch, s, 0, cos_batch_stride, cos_seq_stride, 0)[:, None]
        c = tl.load(cos_ptr + rotary + cols, mask=tile, other=0.0).to(tl.float32)
        sn_partner = tl.load(sin_ptr + rotary + partner, mask=tile, other=0.0).to(tl.float32)
        sign = tl.where(cols < HEAD_DIM // 2, 1.0, -1.0)
    for i in range(HEAD_GROUP):
        head = tl.program_id(1) * HEAD_GROUP + i
        mask = tile & (head < heads)
        x_rows = _row_offsets(batch, s, head, x_batch_stride, x_seq_stride, HEAD_DIM)[:, None]
        x = tl.load(x_ptr + x_rows + cols, mask=mask, other=0.0).to(tl.float32)
        square_mean = _torch_row_sum(x, x, BLOCK_T, ROW_WARPS)[:, None] * (1.0 / HEAD_DIM)
        rstd = tl.rsqrt(square_mean + eps)
        grad_rows = _row_offsets(batch, s, head, out_batch_stride, out_seq_stride, out_head_stride)[:, None]
        dn = tl.load(grad_ptr + grad_rows + cols, mask=mask, other=0.0).to(tl.float32)
        if ROTATE:
            dn_partner = tl.load(grad_ptr + grad_rows + partner, mask=mask, other=0.0).to(tl.float32)
            dn = _rounded(
                _rounded(dn * c, norm_dtype) + sign * _rounded(dn_partner * sn_partner, norm_dtype), norm_dtype
            )
        if WEIGHT_GRAD:
            tl.store(normed_grad_ptr + x_rows + cols, dn.to(norm_dtype), mask=mask)
            rows = (batch * seq + s) * heads + head
            tl.store(rstd_ptr + rows[:, None], rstd, mask=(s < seq)[:, None] & (head < heads))
        dx = _torch_norm_input_grad(dn, gamma, x, rstd, BLOCK_T, HEAD_DIM, ROW_WARPS)
        if EMIT_VALUES:
            values_rows = _row_offsets(batch, s, head, values_batch_stride, values_seq_stride, values_head_stride)
            dv = tl.load(values_grad_ptr + values_rows[:, None] + cols, mask=mask, other=0.0).to(tl.float32)
            values_rstd = tl.rsqrt(square_mean + values_eps)
            values_dx = _torch_norm_input_grad(dv, 1.0, x, values_rstd, BLOCK_T, HEAD_DIM, ROW_WARPS)
            dx = _rounded(dx, norm_dtype) + _rounded(values_dx, norm_dtype)
        tl.store(dx_ptr + x_rows + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _tiling(head_dim: int) -> tuple[int, int]:
    """``(ROW_WARPS, BLOCK_T)`` for one head width."""
    if head_dim % _WARP_ELEMENTS or head_dim // _WARP_ELEMENTS not in _ROW_WARPS:
        raise ValueError(
            f"head_dim {head_dim} is not 128, 256 or 512: the kernels reproduce torch's RMSNorm row reduction over "
            "one, two or four full warps of four elements per thread"
        )
    return head_dim // _WARP_ELEMENTS, max(1, _TILE_ELEMENTS // head_dim)


def _last_dim_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _torch_weight_grad(
    normed_grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """torch's fused RMSNorm weight gradient of the norm's output gradient, in the dtype Gemma's casting gives it: the
    projection's where the weight shares it, else fp32 over upcast copies, then the weight's."""
    compute = x.dtype if weight.dtype == x.dtype else torch.float32
    rows = (-1, head_dim)
    _, grad = torch.ops.aten._fused_rms_norm_backward(
        normed_grad.view(rows).to(compute),
        x.view(rows).to(compute),
        [head_dim],
        rstd.view(-1, 1),
        weight.to(compute),
        [False, True],
    )
    return grad.to(weight.dtype)


class _HeadNormRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cos, sin, head_dim: int, eps: float, values_eps: float | None):
        if x.dim() != 3 or x.shape[-1] % head_dim:
            raise ValueError(f"expected a [batch, seq, heads * {head_dim}] projection, got {tuple(x.shape)}")
        rotate = cos is not None
        if rotate and (cos.requires_grad or sin.requires_grad):
            raise ValueError("the rotary tables carry a gradient, which the fused head norm does not compute")
        batch, seq, width = x.shape
        heads = width // head_dim
        row_warps, block_t = _tiling(head_dim)
        x = x.contiguous()
        if rotate:
            cos = _last_dim_contiguous(cos.expand(batch, seq, head_dim))
            sin = _last_dim_contiguous(sin.expand(batch, seq, head_dim))
            if cos.stride() != sin.stride():
                cos, sin = cos.contiguous(), sin.contiguous()
        # Upstream's rotary multiplies the normed heads, in x's dtype, by the tables, so its output takes their promotion.
        out_dtype = torch.promote_types(x.dtype, cos.dtype) if rotate else x.dtype
        out = torch.empty(batch, heads, seq, head_dim, device=x.device, dtype=out_dtype)
        emit_values = values_eps is not None
        values = torch.empty(out.shape, device=x.device, dtype=x.dtype) if emit_values else out
        rotary = (cos, sin) if rotate else (x, x)
        _forward_kernel[(triton.cdiv(seq, block_t), triton.cdiv(heads, _HEAD_GROUP), batch)](
            x, x if weight is None else weight, *rotary, out, values,
            heads, seq, x.stride(0), x.stride(1), rotary[0].stride(0), rotary[0].stride(1), *out.stride()[:3],
            *values.stride()[:3], eps, values_eps or 0.0,
            HEAD_DIM=head_dim, ROW_WARPS=row_warps, BLOCK_T=block_t, HEAD_GROUP=_HEAD_GROUP,
            HAS_WEIGHT=weight is not None, ROTATE=rotate, EMIT_VALUES=emit_values, num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )  # fmt: skip
        ctx.save_for_backward(x, weight, *(rotary if rotate else (None, None)))
        ctx.head_dim, ctx.eps, ctx.values_eps = head_dim, eps, values_eps
        return (out, values) if emit_values else out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, *values_grad):
        x, weight, cos, sin = ctx.saved_tensors
        batch, seq, width = x.shape
        heads = width // ctx.head_dim
        row_warps, block_t = _tiling(ctx.head_dim)
        grad_out = _last_dim_contiguous(grad_out)
        emit_values = ctx.values_eps is not None
        values_grad = _last_dim_contiguous(values_grad[0]) if emit_values else grad_out
        weight_grad = weight is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(x)
        normed_grad, rstd = dx, dx
        if weight_grad:
            normed_grad = torch.empty_like(x)
            rstd = torch.empty(batch, seq, heads, device=x.device, dtype=torch.float32)
        rotary = (x, x) if cos is None else (cos, sin)
        _backward_kernel[(triton.cdiv(seq, block_t), triton.cdiv(heads, _HEAD_GROUP), batch)](
            x, x if weight is None else weight, *rotary, grad_out, values_grad, dx, normed_grad, rstd,
            heads, seq, x.stride(0), x.stride(1), rotary[0].stride(0), rotary[0].stride(1),
            *grad_out.stride()[:3], *values_grad.stride()[:3], ctx.eps, ctx.values_eps or 0.0,
            HEAD_DIM=ctx.head_dim, ROW_WARPS=row_warps, BLOCK_T=block_t, HEAD_GROUP=_HEAD_GROUP,
            HAS_WEIGHT=weight is not None, ROTATE=cos is not None, EMIT_VALUES=emit_values, WEIGHT_GRAD=weight_grad,
            num_warps=_NUM_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        dweight = _torch_weight_grad(normed_grad, x, rstd, weight, ctx.head_dim) if weight_grad else None
        return dx if ctx.needs_input_grad[0] else None, dweight, None, None, None, None, None


def head_rms_norm_rotary(
    x: torch.Tensor,
    head_dim: int,
    eps: float,
    weight: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """``rotate(F.rms_norm(x.view(B, S, H, head_dim), weight)).transpose(1, 2)`` for a ``[B, S, H * head_dim]``
    projection, as a contiguous ``[B, H, S, head_dim]``. The norm is torch's fused one in Gemma's casting (the weight
    multiplied in fp32, one rounding to ``x``'s dtype); the rotary ``x * cos + rotate_half(x) * sin`` takes
    ``[B or 1, S, head_dim]`` tables and rounds as upstream's ops do, to ``x``'s dtype promoted with the tables'. No
    weight means a weightless norm, no tables no rotary. ``head_dim`` is 128, 256 or 512."""
    return _HeadNormRotary.apply(x, weight, cos, sin, head_dim, eps, None)


def key_value_rms_norm_rotary(
    x: torch.Tensor,
    head_dim: int,
    eps: float,
    weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    values_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keys and values read off one projection, as attention that reuses its key projection for values computes them:
    the keys as :func:`head_rms_norm_rotary`, the values a weightless norm at ``values_eps`` with no rotary, in ``x``'s
    dtype."""
    return _HeadNormRotary.apply(x, weight, cos, sin, head_dim, eps, values_eps)


def warm_head_norm_rotary_kernels(device: torch.device, launch: HeadNormLaunch) -> None:
    """Compile the forward and backward of ``launch``, a weighted one with and without its weight's gradient, and load
    every form of torch's weight-gradient kernel it reaches. Rank-local."""
    head_dim = launch.head_dim
    table = (
        None if launch.table_dtype is None else torch.zeros(1, 2, head_dim, device=device, dtype=launch.table_dtype)
    )
    values_eps = 1e-6 if launch.emit_values else None
    for weight_grad in (True, False) if launch.weight_dtype is not None else (False,):
        x = torch.zeros(1, 2, head_dim, device=device, dtype=launch.dtype, requires_grad=True)
        weight = None
        if launch.weight_dtype is not None:
            weight = torch.zeros(head_dim, device=device, dtype=launch.weight_dtype, requires_grad=weight_grad)
        outputs = _HeadNormRotary.apply(x, weight, table, table, head_dim, 1e-6, values_eps)
        outputs = outputs if launch.emit_values else (outputs,)
        inputs = (x, weight) if weight_grad else (x,)
        torch.autograd.grad(outputs, inputs, [torch.ones_like(o) for o in outputs])
    if launch.weight_dtype is not None:
        weight = torch.zeros(head_dim, device=device, dtype=launch.weight_dtype)
        for rows in _WEIGHT_GRAD_WARM_ROWS:
            x = torch.zeros(rows, head_dim, device=device, dtype=launch.dtype)
            _torch_weight_grad(x, x, torch.ones(rows, device=device), weight, head_dim)
