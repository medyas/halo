"""The element-wise halves of a masked softmax over a tile's fp32 scores, one launch each, whose separate passes run at
memory bandwidth: a causal forward from the scores to the probabilities and log-sum-exp, and the backward from the
scores to the probabilities and the cotangent the matmuls then read."""

import torch
import triton
import triton.language as tl

_BLOCK_KEYS = 512
# Keys a forward program reads per step of its row.
_FORWARD_BLOCK_KEYS = 1024
_FORWARD_WARPS = 8


# Every size and the tile's first query change per call; specialized, each class of them would compile mid-step.
@triton.jit(do_not_specialize=["n_queries", "n_keys", "first_query"])
def _causal_softmax_forward_kernel(
    scores_ptr, probs_ptr, lse_ptr, n_queries, n_keys, first_query, scale, BLOCK_KEYS: tl.constexpr
):
    # int64, as rows * n_keys can exceed 2**31. Row ``r`` is query ``first_query + r % n_queries``.
    row = tl.program_id(0).to(tl.int64)
    n_allowed = (first_query + row % n_queries).to(tl.int32) + 1
    scores_row = scores_ptr + row * n_keys
    offsets = tl.arange(0, BLOCK_KEYS)
    running_max = tl.full([BLOCK_KEYS], float("-inf"), tl.float32)
    running_sum = tl.zeros([BLOCK_KEYS], tl.float32)
    for start in range(0, n_allowed, BLOCK_KEYS):
        keys = start + offsets
        scores = tl.load(scores_row + keys, mask=keys < n_allowed, other=float("-inf")).to(tl.float32) * scale
        new_max = tl.maximum(running_max, scores)
        seen = new_max > float("-inf")
        running_sum = running_sum * tl.where(seen, tl.exp(running_max - new_max), 0.0)
        running_sum += tl.where(seen, tl.exp(scores - new_max), 0.0)
        running_max = new_max
    row_max = tl.max(running_max, 0)
    lse = row_max + tl.log(tl.sum(running_sum * tl.exp(running_max - row_max), 0))
    tl.store(lse_ptr + row, lse)
    probs_row = probs_ptr + row * n_keys
    for start in range(0, n_keys, BLOCK_KEYS):
        keys = start + offsets
        allowed = keys < n_allowed
        scores = tl.load(scores_row + keys, mask=allowed, other=0.0).to(tl.float32) * scale
        probs = tl.where(allowed, tl.exp(scores - lse), 0.0)
        tl.store(probs_row + keys, probs.to(probs_ptr.dtype.element_ty), mask=keys < n_keys)


def causal_softmax_forward(
    scores: torch.Tensor, first_query: int, scale: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``softmax(scores * scale)`` of a tile of queries starting at ``first_query`` over the keys from the first, each
    query reading the keys up to itself: ``probs`` ``[H, Q, K]`` in ``dtype``, zero past each query, and the fp32
    log-sum-exp ``[H, Q]``. ``scores`` is ``[H, Q, K]``, at most fp32, with ``K`` reaching the tile's last query, and
    ``scale`` is positive: a masked key's score is loaded as -inf before the scale multiplies it."""
    heads, queries, keys = scores.shape
    if scores.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"causal_softmax_forward takes 16-bit or fp32 scores, not {scores.dtype}")
    if first_query + queries > keys:
        raise ValueError(f"causal_softmax_forward: {keys} keys stop short of the tile's last query")
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    lse = torch.empty(heads, queries, dtype=torch.float32, device=scores.device)
    _causal_softmax_forward_kernel[(heads * queries,)](
        scores.contiguous(),
        probs,
        lse,
        queries,
        keys,
        first_query,
        scale,
        BLOCK_KEYS=_FORWARD_BLOCK_KEYS,
        num_warps=_FORWARD_WARPS,
    )
    return probs, lse


# Tile shapes and the mask's and normalizers' view offsets change on every call; specialized, each class of them would
# compile its own binary mid-step. A ``None`` output is a constant the compile drops.
@triton.jit(
    do_not_specialize=["n_queries", "n_keys", "stride_allowed"],
    do_not_specialize_on_alignment=["allowed_ptr", "lse_ptr"],
)
def _softmax_backward_kernel(
    scores_ptr,
    allowed_ptr,
    lse_ptr,
    upstream_ptr,
    delta_ptr,
    probs_ptr,
    d_scores_ptr,
    n_queries,
    n_keys,
    stride_allowed,
    scale,
    BLOCK_KEYS: tl.constexpr,
):
    # int64, as rows * n_keys can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    keys = tl.program_id(1) * BLOCK_KEYS + tl.arange(0, BLOCK_KEYS)
    mask = keys < n_keys
    offsets = row * n_keys + keys
    allowed = tl.load(allowed_ptr + (row % n_queries) * stride_allowed + keys, mask=mask, other=0)
    scores = tl.load(scores_ptr + offsets, mask=mask)
    probs = tl.where(allowed > 0, tl.exp(scores * scale - tl.load(lse_ptr + row)), 0.0)
    if probs_ptr is not None:
        tl.store(probs_ptr + offsets, probs, mask=mask)
    if d_scores_ptr is not None:
        upstream = tl.load(upstream_ptr + offsets, mask=mask)
        tl.store(d_scores_ptr + offsets, probs * (upstream - tl.load(delta_ptr + row)) * scale, mask=mask)


def masked_softmax_backward(
    scores: torch.Tensor,
    allowed: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    upstream_scores: torch.Tensor | None,
    delta: torch.Tensor | None,
    writes_probs: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``probs = exp(scores * scale - lse)`` under the ``[Q, K]`` mask ``allowed``, and with ``upstream_scores`` the
    softmax's backward onto its scores, ``probs * (upstream_scores - delta) * scale``, both ``[H, Q, K]`` in ``dtype``.
    ``scores`` and ``upstream_scores`` are ``[H, Q, K]``, ``lse`` and ``delta`` ``[H, Q]``."""
    heads, queries, keys = scores.shape
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device) if writes_probs else None
    d_scores = None if upstream_scores is None else torch.empty(scores.shape, dtype=dtype, device=scores.device)
    allowed = allowed.contiguous() if allowed.stride(-1) != 1 else allowed
    _softmax_backward_kernel[heads * queries, triton.cdiv(keys, _BLOCK_KEYS)](
        scores.contiguous(),
        allowed.view(torch.uint8),
        lse.contiguous(),
        None if upstream_scores is None else upstream_scores.contiguous(),
        None if delta is None else delta.contiguous(),
        probs,
        d_scores,
        queries,
        keys,
        allowed.stride(0),
        scale,
        BLOCK_KEYS=_BLOCK_KEYS,
    )
    return probs, d_scores
