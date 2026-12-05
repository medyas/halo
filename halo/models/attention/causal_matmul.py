"""Causal attention without a mask as matmuls over tiles of queries, each scored against its causal key prefix
alone: fp32 scores at 16-bit GEMM speed, the softmax in one fused pass, and a backward that rebuilds each tile's scores
from the saved log-sum-exp, so no score tensor outlives its tile. Each KV group's query heads stack on the query axis,
so no KV copy is made."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.masked_softmax import causal_softmax_forward, masked_softmax_backward

# Query rows per tile. Smaller tiles skip more of the causal square's masked half and hold a smaller transient, down to
# this floor, below which the GEMMs shrink and lose 5-20%.
_TILE_QUERIES = 512
# A call whose tiles of _WIDE_TILE_QUERIES rows each hold at most _WIDE_TILE_MAX_SCORES scores takes them: there the
# floor's extra launches cost more than the scores they skip (1.5x slower at 2,048 tokens and 16 heads on H200). Past
# it the two run within a few percent, and the floor's transient is the smaller.
_WIDE_TILE_QUERIES = 1024
_WIDE_TILE_MAX_SCORES = 1 << 25
# Every tile's key extent is a dimension of its GEMMs' second operands, where a 16-bit GEMM off a multiple of 8 runs
# several times slower: keys pad with zeros up to one, which the causal mask never reads.
_KEY_ALIGNMENT = 8
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _plan_tiles(batch: int, heads: int, seq: int) -> list[tuple[int, int]]:
    """The ``[start, stop)`` query spans of a row, the last one short where ``seq`` is not a multiple."""
    rows = _WIDE_TILE_QUERIES if batch * heads * seq * _WIDE_TILE_QUERIES <= _WIDE_TILE_MAX_SCORES else _TILE_QUERIES
    return [(start, min(start + rows, seq)) for start in range(0, seq, rows)]


def _aligned_keys(stop: int) -> int:
    return -(-stop // _KEY_ALIGNMENT) * _KEY_ALIGNMENT


def _stacked(tensor: torch.Tensor, kv_heads: int) -> torch.Tensor:
    """``[B, H, T, D]`` as ``[B * KV, H / KV * T, D]``: each KV head's query heads stacked on the query axis."""
    batch, heads, rows, dim = tensor.shape
    return tensor.reshape(batch * kv_heads, heads // kv_heads * rows, dim)


def _causal_allowed(start: int, queries: int, keys: int, device: torch.device) -> torch.Tensor:
    """``[queries, keys]``: query ``start + i`` reads the keys up to itself."""
    return torch.arange(keys, device=device)[None] <= torch.arange(start, start + queries, device=device)[:, None]


def _tile_softmax_backward(q, k, v, upstream, out, lse, start, scale, needs_scores_grad, needs_value_grad):
    """Its own frame, so the tile's fp32 scores and their upstream are freed before the matmuls that read its results.
    The stacked ``[B * KV, G * Q, K]`` products are read per head, ``[B * H, Q, K]``, against one ``[Q, K]`` mask, and
    the probabilities and the scores' gradient come back stacked."""
    rows, queries = lse.shape
    keys = k.shape[1]
    upstream_scores, delta = None, None
    if needs_scores_grad:
        upstream_scores = bmm_fp32(upstream, v.transpose(1, 2)).view(rows, queries, keys)
        delta = (upstream.to(lse.dtype) * out.to(lse.dtype)).sum(-1).view(rows, queries)
    products = masked_softmax_backward(
        bmm_fp32(q, k.transpose(1, 2)).view(rows, queries, keys),
        _causal_allowed(start, queries, keys, q.device),
        lse,
        scale,
        upstream_scores,
        delta,
        needs_value_grad,
        q.dtype,
    )
    return tuple(None if t is None else t.view(q.shape[0], q.shape[1], keys) for t in products)


class _CausalMatmulAttention(torch.autograd.Function):
    """``softmax(q @ k^T * scale) @ v`` under the causal mask, per tile of queries, applied outside autocast. Saves the
    inputs, the output and the fp32 log-sum-exp; the backward rebuilds each tile's scores, with its products at the
    inputs' precision and the key and value gradients summed over tiles in fp32."""

    @staticmethod
    def forward(ctx, query, key, value, scale):
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        # Once, so each tile's key prefix is a view.
        padding = (0, 0, 0, _aligned_keys(seq) - seq)
        key, value = (F.pad(t, padding) if padding[-1] else t.contiguous() for t in (key, value))
        tiles = _plan_tiles(batch, heads, seq)
        out = torch.empty(batch, seq, heads, dim, dtype=query.dtype, device=query.device)
        lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device)
        for start, stop in tiles:
            keys = _aligned_keys(stop)
            q = _stacked(query[:, :, start:stop], kv_heads)
            k = key[:, :, :keys].reshape(batch * kv_heads, keys, dim)
            v = value[:, :, :keys].reshape(batch * kv_heads, keys, dim)
            scores = bmm_fp32(q, k.transpose(1, 2)).view(batch * heads, stop - start, keys)
            probs, tile_lse = causal_softmax_forward(scores, start, scale, query.dtype)
            del scores
            tile_out = torch.bmm(probs.view(batch * kv_heads, -1, keys), v)
            out[:, start:stop] = tile_out.view(batch, heads, stop - start, dim).transpose(1, 2)
            lse[:, :, start:stop] = tile_lse.view(batch, heads, stop - start)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out, lse)
            ctx.tiles, ctx.scale = tiles, scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        batch, heads, seq, dim = query.shape
        kv_heads, padded = key.shape[1], key.shape[2]
        d_query = torch.empty_like(query) if needs_query else None
        # Per KV head over the whole padded row, in fp32, as each tile adds its key prefix's share.
        stacked_shape = (batch * kv_heads, padded, dim)
        d_key = torch.zeros(stacked_shape, dtype=torch.float32, device=key.device) if needs_key else None
        d_value = torch.zeros(stacked_shape, dtype=torch.float32, device=value.device) if needs_value else None
        for start, stop in ctx.tiles:
            keys = _aligned_keys(stop)
            q = _stacked(query[:, :, start:stop], kv_heads)
            k = key[:, :, :keys].reshape(batch * kv_heads, keys, dim)
            upstream = _stacked(grad[:, start:stop].transpose(1, 2), kv_heads)
            probs, d_scores = _tile_softmax_backward(
                q,
                k,
                value[:, :, :keys].reshape(batch * kv_heads, keys, dim),
                upstream,
                _stacked(out[:, start:stop].transpose(1, 2), kv_heads),
                lse[:, :, start:stop].reshape(batch * heads, stop - start),
                start,
                ctx.scale,
                needs_query or needs_key,
                needs_value,
            )
            if needs_query:
                d_query[:, :, start:stop] = bmm_fp32(d_scores, k).to(query.dtype).view(batch, heads, -1, dim)
            if needs_key:
                bmm_fp32(d_scores.transpose(1, 2), q, out=d_key[:, :keys])
            if needs_value:
                bmm_fp32(probs.transpose(1, 2), upstream, out=d_value[:, :keys])
            # Before the next tile's scores exist, not after.
            del probs, d_scores
        return (
            d_query,
            None if d_key is None else d_key.view(key.shape)[:, :, :seq].to(key.dtype),
            None if d_value is None else d_value.view(value.shape)[:, :, :seq].to(value.dtype),
            None,
        )


def _refusal(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> str | None:
    # The softmax forward loads a masked score as -inf before scaling it, so a scale of zero or below gives NaN.
    if not scale > 0:
        return f"a positive scale, got {scale}"
    if not (query.dtype == key.dtype == value.dtype and query.dtype in _DTYPES and query.is_cuda):
        return (
            f"CUDA inputs of one dtype among {_DTYPES}, got {query.dtype}/{key.dtype}/{value.dtype} on {query.device}"
        )
    if not (
        query.dim() == key.dim() == 4
        and key.shape == value.shape
        and query.shape[0] == key.shape[0]
        and query.shape[2:] == key.shape[2:]
        and query.shape[1] % key.shape[1] == 0
    ):
        return (
            "[B, H, S, D] queries over [B, KV, S, D] keys and values with KV dividing H, got "
            f"{tuple(query.shape)}, {tuple(key.shape)} and {tuple(value.shape)}"
        )
    return None


def supports_causal_matmul(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> bool:
    """Whether :func:`causal_matmul_attention` takes these inputs, as autocast leaves them, and ``scale``."""
    return _refusal(query, key, value, scale) is None


def causal_matmul_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """``[B, H, S, D]`` queries over ``[B, KV, S, D]`` keys and values, each query attending the keys up to itself.
    Under autocast the inputs take its dtype, as SDPA's do. Returns ``[B, S, H, D]``; raises on any input
    :func:`supports_causal_matmul` refuses."""
    query, key, value = to_autocast_dtype(query, key, value)
    refusal = _refusal(query, key, value, scale)
    if refusal is not None:
        raise ValueError(f"causal_matmul_attention takes {refusal}")
    with torch.autocast(query.device.type, enabled=False):
        return _CausalMatmulAttention.apply(query, key, value, scale)


def warm_causal_matmul_kernels(*, dtype: torch.dtype, device: torch.device) -> None:
    """Compile the softmax forward and each form of its backward a trained or frozen input reaches, so no rank
    compiles one mid-step. Rank-local; the caller fences it."""
    # Two full tiles and a one-query one.
    heads, kv_heads, seq, dim = 2, 1, 2 * _WIDE_TILE_QUERIES + 1, 16
    for trained in ("qkv", "q", "v"):
        q, k, v = (
            torch.zeros(1, count, seq, dim, dtype=dtype, device=device, requires_grad=name in trained)
            for name, count in (("q", heads), ("k", kv_heads), ("v", kv_heads))
        )
        with torch.enable_grad():
            causal_matmul_attention(q, k, v, 1.0).sum().backward()
