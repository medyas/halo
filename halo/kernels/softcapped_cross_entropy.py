"""Cross-entropy of softcapped logits, bit for bit with a head that runs ``logits / cap``, ``tanh`` and ``* cap`` in bf16,
upcasts, and scores through Liger's Triton cross-entropy. One pass over the raw logits writes each row's loss and
softmax statistics; the backward recomputes the gradient from them and writes the raw logits' gradient in place, through
autograd's own roundings. Neither the softcapped logits nor their fp32 copy is ever built."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from liger_kernel.ops.cross_entropy import LOG2_E, MAX_FUSED_SIZE

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Liger loads its fp32 logits 16 bytes, four elements, per thread. Reading the bf16 logits four at a time gives every
# row reduction the same thread layout as Liger's, hence the same summation order.
_FP32_VECTOR = tl.constexpr(4)
# Liger's launch for an fp32 input on NVIDIA GPUs, Blackwell included.
_NUM_WARPS = 32


@triton.jit
def _tanh_approx(x):
    """``tanh.approx.f32``, which torch's CUDA ``tanh`` equals once rounded to bf16 on every bf16 input (the probe
    checks the GPU at hand). libdevice's ``tanhf`` runs flush-to-zero under Triton and turns subnormals into zeros."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _softcap(raw, inv_cap, cap):
    """``(tanh, capped)`` in ``raw``'s dtype, rounded where torch rounds: the division by a scalar is torch's multiply
    by its fp32 reciprocal, and ``tanh`` is :func:`_tanh_approx` on the upcast value."""
    scaled = (raw.to(tl.float32) * inv_cap).to(raw.dtype)
    tanh_out = _tanh_approx(scaled.to(tl.float32)).to(raw.dtype)
    return tanh_out, (tanh_out.to(tl.float32) * cap).to(raw.dtype)


@triton.jit
def _softcap_backward(grad, tanh_out, inv_cap, cap):
    """The raw logits' gradient from the fp32 gradient of the upcast softcapped logits, through autograd's nodes:
    the cast back, ``grad * cap``, ``tanh_backward`` in the dtype's own operators (``b * b``, ``1 - ·`` and ``a * ·``,
    each rounded), and ``grad / cap`` as the reciprocal multiply. Its kernel compiles without fp contraction, which
    would fold ``1 - b * b`` into one fused multiply-add rounded once."""
    dtype = tanh_out.dtype
    d_tanh = (grad.to(dtype).to(tl.float32) * cap).to(dtype)
    tanh_f32 = tanh_out.to(tl.float32)
    one_minus_square = (1.0 - (tanh_f32 * tanh_f32).to(dtype).to(tl.float32)).to(dtype)
    d_scaled = (d_tanh.to(tl.float32) * one_minus_square.to(tl.float32)).to(dtype)
    return (d_scaled.to(tl.float32) * inv_cap).to(dtype)


# The targets are read one element at a time, so their alignment changes no instruction; keyed on it, those a batch-1 row
# shifts out of its padded labels (eight bytes past an aligned start) would select a binary the probe never built.
@triton.jit(do_not_specialize_on_alignment=["targets_ptr"])
def _softcapped_ce_forward_kernel(
    logits_ptr,
    logits_stride,
    targets_ptr,
    loss_ptr,
    row_max_ptr,
    row_sum_ptr,
    hit_ptr,
    entropy_ptr,
    n_cols,
    n_non_ignore,
    ignore_index,
    inv_cap,
    cap,
    MEAN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Liger's first pass (``liger_cross_entropy_kernel`` without weights, smoothing or z-loss) over the softcapped
    logits, plus each row's statistics, argmax hit and entropy. An ignored row writes nothing."""
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(targets_ptr + row)
    if y == ignore_index:
        return
    logits_ptr += row * logits_stride

    m = float("-inf")
    d = 0.0
    weighted = 0.0
    argmax_idx = 0
    _tanh_y, capped_y = _softcap(tl.load(logits_ptr + y), inv_cap, cap)
    ori_X_y = capped_y.to(tl.float32)
    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = tl.max_contiguous(i + tl.arange(0, BLOCK_SIZE), _FP32_VECTOR)
        in_row = X_offsets < n_cols
        _tanh, capped = _softcap(tl.load(logits_ptr + X_offsets, mask=in_row, other=0.0), inv_cap, cap)
        X_block = tl.where(in_row, capped.to(tl.float32), float("-inf"))
        block_max = tl.max(X_block)
        masked_offsets = tl.where(X_block == block_max, X_offsets, n_cols)
        argmax_idx = tl.where(block_max > m, tl.min(masked_offsets), argmax_idx)
        m_new = tl.maximum(m, block_max)
        rescale = tl.exp2((m - m_new) * LOG2_E)
        exps = tl.exp2((X_block - m_new) * LOG2_E)
        d = d * rescale + tl.sum(exps)
        weighted = weighted * rescale + tl.sum(tl.where(in_row, exps * X_block, 0.0))
        m = m_new

    lse = m + tl.log(d)
    loss = lse - ori_X_y
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)
    tl.store(row_max_ptr + row, m)
    tl.store(row_sum_ptr + row, d)
    tl.store(hit_ptr + row, tl.where(argmax_idx == y, 1.0, 0.0))
    tl.store(entropy_ptr + row, lse - weighted / d)


@triton.jit(do_not_specialize_on_alignment=["targets_ptr", "grad_loss_ptr"])
def _softcapped_ce_backward_kernel(
    logits_ptr,
    logits_stride,
    targets_ptr,
    row_max_ptr,
    row_sum_ptr,
    grad_loss_ptr,
    n_cols,
    n_non_ignore,
    ignore_index,
    inv_cap,
    cap,
    MEAN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Liger's second pass and its backward's multiply by the loss gradient (exact also at 1.0, where Liger skips
    it), then the softcap's backward; the raw logits' gradient overwrites them row by row."""
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(targets_ptr + row)
    logits_ptr += row * logits_stride
    grad_loss = tl.load(grad_loss_ptr)

    if y == ignore_index:
        # Liger's zero row times the loss gradient; the softcap's backward keeps that zero, sign included.
        zeros = (tl.zeros((BLOCK_SIZE,), tl.float32) * grad_loss).to(logits_ptr.dtype.element_ty)
        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(logits_ptr + X_offsets, zeros, mask=X_offsets < n_cols)
        return

    m = tl.load(row_max_ptr + row)
    d = tl.load(row_sum_ptr + row)
    _tanh_y, capped_y = _softcap(tl.load(logits_ptr + y), inv_cap, cap)
    ori_X_y = capped_y.to(tl.float32)
    # Liger's true-class term: the softmax, minus one before the reduction scale.
    dx_y = tl.exp2((ori_X_y - m) * LOG2_E) / d + -1.0
    if MEAN:
        dx_y = dx_y / n_non_ignore
    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        in_row = X_offsets < n_cols
        tanh_out, capped = _softcap(tl.load(logits_ptr + X_offsets, mask=in_row, other=0.0), inv_cap, cap)
        grad = tl.exp2((capped.to(tl.float32) - m) * LOG2_E) / d
        if MEAN:
            grad = grad / n_non_ignore
        grad = tl.where(X_offsets == y, dx_y, grad) * grad_loss
        tl.store(logits_ptr + X_offsets, _softcap_backward(grad, tanh_out, inv_cap, cap), mask=in_row)


def _launch_config(n_cols: int) -> dict:
    return {"BLOCK_SIZE": min(MAX_FUSED_SIZE, triton.next_power_of_2(n_cols)), "num_warps": _NUM_WARPS}


def _count_supervised(targets: torch.Tensor, n_cols: int) -> int:
    """The supervised count, read on the host as Liger reads it; raises on a target outside ``[0, n_cols)``."""
    supervised = targets != LABEL_IGNORE_INDEX
    out_of_range = supervised & ((targets < 0) | (targets >= n_cols))
    count, bad = torch.stack((supervised.sum(), out_of_range.sum())).tolist()
    if bad:
        raise ValueError(f"{bad} target(s) fall outside the vocabulary [0, {n_cols}) and are not the ignore index.")
    return count


class _SoftcappedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, softcap, mean):
        rows, n_cols = logits.shape
        n_non_ignore = _count_supervised(targets, n_cols)
        # Separate allocations: each buffer starts aligned, so every launch takes the binary the warm-up built.
        loss_1d, hits, entropy = (torch.zeros(rows, dtype=torch.float32, device=logits.device) for _ in range(3))
        row_max, row_sum = (torch.empty(rows, dtype=torch.float32, device=logits.device) for _ in range(2))
        # Contraction stays on: Liger's running-sum rescale is a fused multiply-add as well.
        _softcapped_ce_forward_kernel[(rows,)](
            logits, logits.stride(0), targets, loss_1d, row_max, row_sum, hits, entropy,
            n_cols, n_non_ignore, LABEL_IGNORE_INDEX, 1.0 / softcap, softcap, MEAN=mean, **_launch_config(n_cols),
        )  # fmt: skip
        ctx.save_for_backward(logits, targets, row_max, row_sum)
        ctx.softcap, ctx.mean, ctx.n_non_ignore = softcap, mean, n_non_ignore
        supervised = max(n_non_ignore, 1)
        accuracy, mean_entropy = hits.sum() / supervised, entropy.sum() / supervised
        ctx.mark_non_differentiable(accuracy, mean_entropy)
        # Liger's loss is torch's sum over every row, the ignored rows' zeros included.
        return torch.sum(loss_1d), accuracy, mean_entropy

    @staticmethod
    def backward(ctx, grad_loss, _grad_accuracy, _grad_entropy):
        logits, targets, row_max, row_sum = ctx.saved_tensors
        rows, n_cols = logits.shape
        _softcapped_ce_backward_kernel[(rows,)](
            logits, logits.stride(0), targets, row_max, row_sum, grad_loss.contiguous(),
            n_cols, ctx.n_non_ignore, LABEL_IGNORE_INDEX, 1.0 / ctx.softcap, ctx.softcap, MEAN=ctx.mean,
            enable_fp_fusion=False, **_launch_config(n_cols),
        )  # fmt: skip
        return logits, None, None, None


def is_softcapped_cross_entropy_input(logits: torch.Tensor) -> bool:
    """Whether :func:`softcapped_cross_entropy` reproduces the head over ``logits``: bf16 on CUDA, rows contiguous."""
    return logits.is_cuda and logits.dtype == torch.bfloat16 and logits.dim() == 2 and logits.stride(1) == 1


def softcapped_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    softcap: float,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, token_accuracy, token_entropy)`` of ``softcap · tanh(logits / softcap)`` against ``targets`` ``[N]``,
    bit for bit in the loss and the gradient with transformers' ``ForCausalLMLoss`` over those ops in bf16 and Liger's
    cross-entropy: a mean over the supervised targets, or with ``num_items_in_batch`` a sum divided by it. ``logits``
    ``[N, V]`` (:func:`is_softcapped_cross_entropy_input`) are consumed: after the backward their storage holds their
    gradient. The accuracy is the argmax hit rate and the entropy the mean softmax entropy, over the supervised targets.
    Reads the supervised count on the host."""
    loss, accuracy, entropy = _SoftcappedCrossEntropy.apply(
        logits, targets, float(softcap), num_items_in_batch is None
    )
    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss, accuracy, entropy
