"""Triton kernels for a per-head RMSNorm followed by the rotary embedding, as attention applies them to its query and
key projections (and the weightless norm to its values): one read of the projection, fp32 math, one rounding, written
head-major. A program owns whole rows and its own slice of the weight gradient, so a run is repeatable, and sizes and
strides are runtime arguments: one compile per head width, dtype and flag set serves every batch and sequence length."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements of one half-head tile a program holds per load; sets the tokens a program takes per step.
_TILE_ELEMENTS = 512
_NUM_WARPS = 2
# Heads one program walks, reading each token's rotary tables once for all of them.
_HEAD_GROUP = 2
# Programs that split the tokens of a backward pass, each writing its own fp32 weight-gradient row.
_BACKWARD_PROGRAMS = 1024

_FORWARD_SIZES = (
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
_BACKWARD_SIZES = (*_FORWARD_SIZES, "seq_per_program")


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


@triton.jit(do_not_specialize=_FORWARD_SIZES)
def _forward_kernel(
    x_ptr, weight_ptr, cos_ptr, sin_ptr, out_ptr, values_ptr,
    heads, seq, x_batch_stride, x_seq_stride, cos_batch_stride, cos_seq_stride,
    out_batch_stride, out_head_stride, out_seq_stride,
    values_batch_stride, values_head_stride, values_seq_stride,
    eps, values_eps,
    HALF: tl.constexpr, BLOCK_HALF: tl.constexpr, BLOCK_T: tl.constexpr, HEAD_GROUP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr, ROTATE: tl.constexpr, EMIT_VALUES: tl.constexpr,
):  # fmt: skip
    batch = tl.program_id(2).to(tl.int64)
    s = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_HALF)
    col_ok = cols < HALF
    tile = (s < seq)[:, None] & col_ok[None, :]
    if HAS_WEIGHT:
        w1 = tl.load(weight_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(weight_ptr + HALF + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
    if ROTATE:
        rotary = _row_offsets(batch, s, 0, cos_batch_stride, cos_seq_stride, 0)[:, None] + cols[None, :]
        c1 = tl.load(cos_ptr + rotary, mask=tile, other=0.0).to(tl.float32)
        c2 = tl.load(cos_ptr + rotary + HALF, mask=tile, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + rotary, mask=tile, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + rotary + HALF, mask=tile, other=0.0).to(tl.float32)
    for i in range(HEAD_GROUP):
        head = tl.program_id(1) * HEAD_GROUP + i
        mask = tile & (head < heads)
        x_rows = _row_offsets(batch, s, head, x_batch_stride, x_seq_stride, 2 * HALF)[:, None] + cols[None, :]
        x1 = tl.load(x_ptr + x_rows, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_rows + HALF, mask=mask, other=0.0).to(tl.float32)
        square_mean = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF)
        rstd = tl.rsqrt(square_mean + eps)[:, None]
        y1 = x1 * rstd
        y2 = x2 * rstd
        if HAS_WEIGHT:
            y1 *= w1
            y2 *= w2
        if ROTATE:
            y1, y2 = y1 * c1 - y2 * s1, y2 * c2 + y1 * s2
        out_rows = _row_offsets(batch, s, head, out_batch_stride, out_seq_stride, out_head_stride)
        out_rows = out_rows[:, None] + cols[None, :]
        tl.store(out_ptr + out_rows, y1.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + out_rows + HALF, y2.to(out_ptr.dtype.element_ty), mask=mask)
        if EMIT_VALUES:
            values_rstd = tl.rsqrt(square_mean + values_eps)[:, None]
            values_rows = _row_offsets(batch, s, head, values_batch_stride, values_seq_stride, values_head_stride)
            values_rows = values_rows[:, None] + cols[None, :]
            tl.store(values_ptr + values_rows, (x1 * values_rstd).to(values_ptr.dtype.element_ty), mask=mask)
            tl.store(values_ptr + values_rows + HALF, (x2 * values_rstd).to(values_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_input_grad(dn1, dn2, x1, x2, rstd, HALF: tl.constexpr):
    """``r * dn - x * r^3 * mean(dn * x)``, the gradient of ``x * r`` for ``r = rsqrt(mean(x^2) + eps)``."""
    coefficient = rstd * rstd * rstd * (tl.sum(dn1 * x1, axis=1) + tl.sum(dn2 * x2, axis=1))[:, None] / (2 * HALF)
    return dn1 * rstd - x1 * coefficient, dn2 * rstd - x2 * coefficient


@triton.jit(do_not_specialize=_BACKWARD_SIZES)
def _backward_kernel(
    x_ptr, weight_ptr, cos_ptr, sin_ptr, grad_ptr, values_grad_ptr, dx_ptr, dweight_ptr,
    heads, seq, seq_per_program, x_batch_stride, x_seq_stride, cos_batch_stride, cos_seq_stride,
    out_batch_stride, out_head_stride, out_seq_stride,
    values_batch_stride, values_head_stride, values_seq_stride,
    eps, values_eps,
    HALF: tl.constexpr, BLOCK_HALF: tl.constexpr, BLOCK_T: tl.constexpr, HEAD_GROUP: tl.constexpr,
    HAS_WEIGHT: tl.constexpr, ROTATE: tl.constexpr, EMIT_VALUES: tl.constexpr, WEIGHT_GRAD: tl.constexpr,
):  # fmt: skip
    # With n = x * r and y = rotate(n * w): dn = rotate^T(dy), dw = sum over rows of dn * n, and dx is the norm's input
    # gradient of dn * w, plus the values' under their own r.
    batch = tl.program_id(2).to(tl.int64)
    cols = tl.arange(0, BLOCK_HALF)
    col_ok = cols < HALF
    if HAS_WEIGHT:
        w1 = tl.load(weight_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
        w2 = tl.load(weight_ptr + HALF + cols, mask=col_ok, other=0.0).to(tl.float32)[None, :]
    dw1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    first = tl.program_id(0) * seq_per_program
    last = tl.minimum(first + seq_per_program, seq)
    for start in range(first, last, BLOCK_T):
        s = start + tl.arange(0, BLOCK_T)
        tile = (s < last)[:, None] & col_ok[None, :]
        if ROTATE:
            rotary = _row_offsets(batch, s, 0, cos_batch_stride, cos_seq_stride, 0)[:, None] + cols[None, :]
            c1 = tl.load(cos_ptr + rotary, mask=tile, other=0.0).to(tl.float32)
            c2 = tl.load(cos_ptr + rotary + HALF, mask=tile, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + rotary, mask=tile, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + rotary + HALF, mask=tile, other=0.0).to(tl.float32)
        for i in range(HEAD_GROUP):
            head = tl.program_id(1) * HEAD_GROUP + i
            mask = tile & (head < heads)
            x_rows = _row_offsets(batch, s, head, x_batch_stride, x_seq_stride, 2 * HALF)[:, None] + cols[None, :]
            x1 = tl.load(x_ptr + x_rows, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_rows + HALF, mask=mask, other=0.0).to(tl.float32)
            square_mean = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF)
            rstd = tl.rsqrt(square_mean + eps)[:, None]
            grad_rows = _row_offsets(batch, s, head, out_batch_stride, out_seq_stride, out_head_stride)
            grad_rows = grad_rows[:, None] + cols[None, :]
            dn1 = tl.load(grad_ptr + grad_rows, mask=mask, other=0.0).to(tl.float32)
            dn2 = tl.load(grad_ptr + grad_rows + HALF, mask=mask, other=0.0).to(tl.float32)
            if ROTATE:
                dn1, dn2 = dn1 * c1 + dn2 * s2, dn2 * c2 - dn1 * s1
            if WEIGHT_GRAD:
                dw1 += tl.sum(dn1 * x1 * rstd, axis=0)
                dw2 += tl.sum(dn2 * x2 * rstd, axis=0)
            if HAS_WEIGHT:
                dn1 *= w1
                dn2 *= w2
            dx1, dx2 = _norm_input_grad(dn1, dn2, x1, x2, rstd, HALF)
            if EMIT_VALUES:
                values_rows = _row_offsets(batch, s, head, values_batch_stride, values_seq_stride, values_head_stride)
                values_rows = values_rows[:, None] + cols[None, :]
                dv1 = tl.load(values_grad_ptr + values_rows, mask=mask, other=0.0).to(tl.float32)
                dv2 = tl.load(values_grad_ptr + values_rows + HALF, mask=mask, other=0.0).to(tl.float32)
                values_dx1, values_dx2 = _norm_input_grad(
                    dv1, dv2, x1, x2, tl.rsqrt(square_mean + values_eps)[:, None], HALF
                )
                dx1 += values_dx1
                dx2 += values_dx2
            tl.store(dx_ptr + x_rows, dx1.to(dx_ptr.dtype.element_ty), mask=mask)
            tl.store(dx_ptr + x_rows + HALF, dx2.to(dx_ptr.dtype.element_ty), mask=mask)
    if WEIGHT_GRAD:
        program = (tl.program_id(0) * tl.num_programs(2) + batch) * tl.num_programs(1) + tl.program_id(1)
        tl.store(dweight_ptr + program * (2 * HALF) + cols, dw1, mask=col_ok)
        tl.store(dweight_ptr + program * (2 * HALF) + HALF + cols, dw2, mask=col_ok)


def _tiling(head_dim: int) -> tuple[int, int, int]:
    """``(HALF, BLOCK_HALF, BLOCK_T)`` for one head width."""
    if head_dim % 2:
        raise ValueError(f"head_dim {head_dim} is odd; the rotary embedding pairs the two halves of a head")
    half = head_dim // 2
    block_half = triton.next_power_of_2(half)
    return half, block_half, max(1, _TILE_ELEMENTS // block_half)


def _last_dim_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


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
        half, block_half, block_t = _tiling(head_dim)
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
            HALF=half, BLOCK_HALF=block_half, BLOCK_T=block_t, HEAD_GROUP=_HEAD_GROUP,
            HAS_WEIGHT=weight is not None, ROTATE=rotate, EMIT_VALUES=emit_values, num_warps=_NUM_WARPS,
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
        half, block_half, block_t = _tiling(ctx.head_dim)
        grad_out = _last_dim_contiguous(grad_out)
        emit_values = ctx.values_eps is not None
        values_grad = _last_dim_contiguous(values_grad[0]) if emit_values else grad_out
        weight_grad = weight is not None and ctx.needs_input_grad[1]
        head_groups = triton.cdiv(heads, _HEAD_GROUP)
        programs = max(1, min(triton.cdiv(seq, block_t), _BACKWARD_PROGRAMS // (head_groups * batch)))
        seq_per_program = triton.cdiv(triton.cdiv(seq, programs), block_t) * block_t
        programs = triton.cdiv(seq, seq_per_program)
        dx = torch.empty_like(x)
        partial = dx
        if weight_grad:
            partial = torch.empty(programs * batch * head_groups, ctx.head_dim, device=x.device, dtype=torch.float32)
        rotary = (x, x) if cos is None else (cos, sin)
        _backward_kernel[(programs, head_groups, batch)](
            x, x if weight is None else weight, *rotary, grad_out, values_grad, dx, partial,
            heads, seq, seq_per_program, x.stride(0), x.stride(1), rotary[0].stride(0), rotary[0].stride(1),
            *grad_out.stride()[:3], *values_grad.stride()[:3], ctx.eps, ctx.values_eps or 0.0,
            HALF=half, BLOCK_HALF=block_half, BLOCK_T=block_t, HEAD_GROUP=_HEAD_GROUP,
            HAS_WEIGHT=weight is not None, ROTATE=cos is not None, EMIT_VALUES=emit_values, WEIGHT_GRAD=weight_grad,
            num_warps=_NUM_WARPS,
        )  # fmt: skip
        dweight = partial.sum(dim=0).to(weight.dtype) if weight_grad else None
        return dx if ctx.needs_input_grad[0] else None, dweight, None, None, None, None, None


def head_rms_norm_rotary(
    x: torch.Tensor,
    head_dim: int,
    eps: float,
    weight: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
) -> torch.Tensor:
    """``rotate(rms_norm(x.view(B, S, H, head_dim)) * weight).transpose(1, 2)`` for a ``[B, S, H * head_dim]``
    projection, as a contiguous ``[B, H, S, head_dim]``. The norm and weight multiply run in fp32 (Gemma's casting) and
    the rotary ``x * cos + rotate_half(x) * sin`` takes ``[B or 1, S, head_dim]`` tables; one rounding, to ``x``'s dtype
    promoted with the tables' as upstream's rotary promotes. No weight means a weightless norm, no tables no rotary."""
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
    """Compile the forward and backward of ``launch``, a weighted one with and without its weight's gradient.
    Rank-local."""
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
