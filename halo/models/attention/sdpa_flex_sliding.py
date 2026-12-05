"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on matmul
attention within its budget and past it on tiled causal matmul attention, or on packed rows mem-efficient attention per
document; the rest on ``sdpa``. Opt-in, off the bf16 arithmetic: sliding layers no longer than their window on FA3 or
FlexAttention."""

from __future__ import annotations

import functools
import logging

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.score_softmax import (
    find_score_softmax_mismatch,
    score_softmax_backward,
    score_softmax_forward,
    supports_score_softmax,
)
from halo.log import warn_once
from halo.models.attention.causal_matmul import (
    causal_matmul_attention,
    supports_causal_matmul,
    warm_causal_matmul_kernels,
)
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a causal global layer moves to tiled causal matmul attention, any other
# to mem-efficient attention.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+. A length-dependent choice would be a guard the compiled
# kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1
_FLASH_DTYPES = (torch.bfloat16, torch.float16)

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()

# The first fused score-softmax form the warm-up's probe found off torch's bits, which keeps matmul attention unfused.
_global_softmax_mismatch: str | None = None


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    tuned = (
        query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM and is_blackwell_gpu()
    )
    kernel_options = _SM100_SLIDING_KERNEL_OPTIONS if tuned else None
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


def _score_matmul_grads(
    ctx, query: torch.Tensor, key_t: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The score GEMM's input gradients from its 16-bit output gradient."""
    grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
    grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
    return grad_query, grad_key_t


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        return _score_matmul_grads(ctx, query, key_t, grad.to(query.dtype))


class _FusedScoreSoftmax(torch.autograd.Function):
    """:class:`_Fp32ScoreMatmul`'s GEMMs with the score-sized passes between them and the value GEMM (scale, mask
    fill, softmax and bf16 cast; their backward) each one bitwise kernel. The fp32 scores turn into the saved
    probabilities in place, so a call holds the bytes ``MATMUL_GLOBAL_BUDGET_BYTES`` counts and no transient fp32
    copy."""

    @staticmethod
    def forward(ctx, query, key_t, mask, q_len, scaling):
        probs = bmm_fp32(query, key_t)
        weights = score_softmax_forward(probs, mask, q_len, scaling)
        ctx.save_for_backward(query, key_t, probs, mask)
        ctx.q_len, ctx.scaling = q_len, scaling
        return weights

    @staticmethod
    def backward(ctx, grad):
        query, key_t, probs, mask = ctx.saved_tensors
        grad = score_softmax_backward(grad, probs, mask, ctx.q_len, ctx.scaling)
        return *_score_matmul_grads(ctx, query, key_t, grad), None, None, None


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    masked = None
    if attention_mask is not None and not causal:
        masked = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    if (causal or masked is not None) and _fuses_global_softmax(q, query.dtype, kv_len, scaling):
        mask = None if causal else masked.expand(batch, kv_heads, group, q_len, kv_len)
        weights = _FusedScoreSoftmax.apply(q, k.transpose(1, 2), mask, q_len, scaling)
    else:
        scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
        if scaling != 1.0:
            scores.mul_(scaling)
        scores = scores.view(batch, kv_heads, group, q_len, kv_len)
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril() if causal else masked
        if allowed is not None:
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
        scores = torch.softmax(scores, dim=-1)
        weights = scores.to(query.dtype)
    out = torch.matmul(weights.view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """The KV heads repeat per query group as SDPA repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * seq, heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _attends_causally(
    query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None, is_causal: bool
) -> bool:
    """A causal call with no mask, or a mask allowing each query exactly the keys of its row up to itself (one
    unpadded document per row, read once per mask tensor)."""
    if attention_mask is None:
        return is_causal
    if attention_mask.shape != (query.shape[0], 1, query.shape[-2], key.shape[-2]):
        return False
    documents = causal_documents(attention_mask)
    return documents is not None and documents[0].numel() == query.shape[0] + 1


def _is_within_matmul_budget(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Whether matmul attention's saved scores fit ``MATMUL_GLOBAL_BUDGET_BYTES``."""
    return query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES


def _uses_mem_efficient_sdpa_only(head_dim: int) -> bool:
    """Whether SDPA would run a causal call at this head width on its mem-efficient kernel alone."""
    return head_dim > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled()


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the call the warm-up compiles for the module."""
    return (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
        and _is_warmed_call(module, query, key, value, scaling)
    )


def _is_warmed_call(
    module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float | None
) -> bool:
    """The heads, widths and scaling of the call the warm-up compiles for the module, so no call compiles mid-run."""
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _is_short_sliding_call(
    query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None, window: int | None, causal: bool
) -> bool:
    """A causal sliding call with no mask over at most its window of keys, which every key up to the query's own
    allows, where SDPA would run it on its mem-efficient kernel alone."""
    return (
        attention_mask is None
        and causal
        and window is not None
        and query.shape[-2] == key.shape[-2] <= window
        and _uses_mem_efficient_sdpa_only(query.shape[-1])
    )


@functools.cache
def _find_causal_flash_kernel():
    """FA3's dense kernel where a build imports on Hopper, measured ahead of compiled FlexAttention on these calls;
    ``None`` elsewhere. Blackwell keeps FlexAttention, as FA4's head_dim-256 kernel is unmeasured on them."""
    if not is_hopper_gpu():
        return None
    try:
        return flash_kernel("flash_attention_3", varlen=False)
    except ImportError:
        return None


def _supports_flash(query: torch.Tensor, value: torch.Tensor) -> bool:
    head_dim = query.shape[-1]
    return query.dtype in _FLASH_DTYPES and head_dim == value.shape[-1] <= FLASH_MAX_HEAD_DIM and head_dim % 8 == 0


def _flash_causal_attention(kernel, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float):
    """``[B, S, H, D]``, each query attending the keys from the first up to itself."""
    deterministic = {"deterministic": True} if flash_attention_deterministic() else {}
    with torch.autocast(query.device.type, enabled=False):
        out = kernel(
            *(t.transpose(1, 2) for t in (query, key, value)), softmax_scale=scale, causal=True, **deterministic
        )
    return out[0] if isinstance(out, tuple) else out  # a build before ``return_attn_probs`` returns the LSE too


@functools.lru_cache(maxsize=8)
def _causal_block_mask(length: int, device: torch.device) -> BlockMask:
    positions = torch.arange(length, dtype=torch.int32, device=device)
    return interval_block_mask(torch.zeros_like(positions), positions, length)


def _short_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float | None,
    scale: float,
) -> torch.Tensor | None:
    """FA3 where it imports, else compiled FlexAttention under a causal block mask on the module's warmed call;
    ``None`` leaves the call to SDPA's causal kernel."""
    kernel = _find_causal_flash_kernel()
    cast = to_autocast_dtype(query, key, value)
    if kernel is not None and _supports_flash(cast[0], cast[2]):
        return _flash_causal_attention(kernel, *cast, scale)
    if (
        query.shape[-2] > _TILE
        and _flex_widths(query.shape[-1], value.shape[-1])
        and _is_warmed_call(module, query, key, value, scaling)
    ):
        block_mask = _causal_block_mask(query.shape[-2], query.device)
        return _block_sparse_attention(query, key, value, [block_mask] * query.shape[0], scaling)
    return None


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only global calls within the budget on matmul attention, causal ones past it on tiled causal
    matmul attention, masked causal calls on FlexAttention, wide-head ones past the budget on mem-efficient attention
    per document, the rest on ``sdpa``. Unless switched off, unmasked short sliding calls take FA3 or FlexAttention."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        and _uses_mem_efficient_sdpa_only(query.shape[-1])
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    causal = module.is_causal if is_causal is None else is_causal
    within_budget = mem_efficient_only and _is_within_matmul_budget(query, key)
    # Only where base leaves matmul attention for mem-efficient SDPA, which tiled beats 5-7x per layer; within the
    # budget the fused matmul path is as fast and keeps base's bits.
    if (
        uses_tiled_global_attention()
        and mem_efficient_only
        and not within_budget
        and _attends_causally(query, key, attention_mask, causal)
    ):
        cast = to_autocast_dtype(query, key, value)
        if supports_causal_matmul(*cast, scale):
            return causal_matmul_attention(*cast, scale), None
    if (
        uses_short_sliding_attention()
        and eligible
        and _is_short_sliding_call(query, key, attention_mask, sliding_window, causal)
    ):
        out = _short_sliding_attention(module, query, key, value, scaling, scale)
        if out is not None:
            return out, None
    if within_budget:
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            return _varlen_causal_attention(query, key, value, documents, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def _sdpa_mask_within_window(
    *, kv_length: int, q_offset=0, kv_offset=0, local_size: int | None = None, **kwargs
) -> torch.Tensor | None:
    """transformers' ``sdpa_mask``, minus a window no longer than the row while :func:`uses_short_sliding_attention`:
    a sliding layer allows query ``q`` the keys ``q - window < k <= q``, so over at most ``window`` keys from the row's
    start it allows every causal one (a chunk as long holds them all too), yet transformers builds its mask from
    ``kv_length == window`` on. Such a row then gets no mask unless padded or packed, as one shorter than the window
    does."""
    if (
        uses_short_sliding_attention()
        and local_size is not None
        and kv_length <= local_size
        and all(isinstance(offset, int) and offset == 0 for offset in (q_offset, kv_offset))
    ):
        local_size = None
    return sdpa_mask(kv_length=kv_length, q_offset=q_offset, kv_offset=kv_offset, local_size=local_size, **kwargs)


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, _sdpa_mask_within_window)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, past its budget, tiled causal attention (packed rows: per-document mem-efficient "
            "attention), the rest on SDPA; "
            f"tiled global attention {'on' if uses_tiled_global_attention() else 'off'}, short sliding attention "
            f"{'on' if uses_short_sliding_attention() else 'off'}."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def uses_tiled_global_attention() -> bool:
    """Default on: causal wide-head global calls past matmul attention's budget run tiled causal matmul attention
    instead of mem-efficient SDPA, off its bf16 arithmetic."""
    return env_flag("HALO_TILED_GLOBAL_ATTENTION", True)


def uses_short_sliding_attention() -> bool:
    """Default on: sliding rows no longer than their window lose their dense mask and run FA3 or FlexAttention, off
    SDPA's bf16 arithmetic."""
    return env_flag("HALO_SHORT_SLIDING_ATTENTION", True)


def uses_fused_global_softmax() -> bool:
    """Default on: matmul attention's scale, mask fill, softmax and casts run as bitwise Triton kernels."""
    return env_flag("HALO_FUSED_GLOBAL_SOFTMAX", True)


def _fuses_global_softmax(q: torch.Tensor, weights_dtype: torch.dtype, kv_len: int, scaling: float) -> bool:
    return (
        uses_fused_global_softmax()
        and _global_softmax_mismatch is None
        and q.is_cuda
        and torch.version.hip is None
        and q.dtype == weights_dtype == torch.bfloat16
        and scaling > 0
        and supports_score_softmax(kv_len)
    )


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def _find_cuda_device(device: torch.device | None) -> torch.device | None:
    if device is None:
        return torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else None
    return device if device.type == "cuda" else None


def _warm_global_layer_kernels(model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device) -> None:
    """The tiled causal matmul kernels, where a global call SDPA runs on mem-efficient alone reaches them past the
    matmul budget."""
    if any(
        call.window is None and call.head_dim == call.v_head_dim and _uses_mem_efficient_sdpa_only(call.head_dim)
        for call in attention_calls(model)
    ):
        warm_causal_matmul_kernels(dtype=dtype, device=device)


def _warm_global_softmax_kernels(model: torch.nn.Module, *, device: torch.device) -> None:
    """The fused score-softmax kernels at each scale a matmul-attention call reaches, held to torch's bits on a seeded
    probe (another GPU or build may round otherwise): a form off them sends every later call to the unfused ops."""
    global _global_softmax_mismatch
    scales = {
        call.head_dim**-0.5 if call.scaling is None else call.scaling
        for call in attention_calls(model)
        if call.window is None and call.head_dim == call.v_head_dim and _uses_mem_efficient_sdpa_only(call.head_dim)
    }
    for scale in sorted(scale for scale in scales if scale > 0):
        mismatch = find_score_softmax_mismatch(device, scale)
        if mismatch is not None:
            _global_softmax_mismatch = mismatch
            logger.warning(
                f"Matmul attention runs its unfused softmax: the fused score-softmax kernels' {mismatch} differs from "
                f"torch's on {device} at scale {scale}. Training proceeds bit for bit, without the fused passes' speed."
            )
            return


def _warm_short_sliding_kernels(model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device) -> None:
    """FA3's kernels for each sliding call a row no longer than its window takes there, at a row of the window's
    length, so no rank loads them mid-step. FlexAttention serves those rows on the masked calls' warmed graphs."""
    kernel = _find_causal_flash_kernel()
    if kernel is None or dtype not in _FLASH_DTYPES:
        return
    for call in sorted(attention_calls(model), key=str):
        if not (
            call.window
            and call.head_dim == call.v_head_dim
            and call.head_dim <= FLASH_MAX_HEAD_DIM
            and call.head_dim % 8 == 0
            and _uses_mem_efficient_sdpa_only(call.head_dim)
        ):
            continue
        q, k, v = (
            torch.zeros(1, heads, call.window, call.head_dim, device=device, dtype=dtype, requires_grad=True)
            for heads in (call.heads, call.kv_heads, call.kv_heads)
        )
        scale = call.head_dim**-0.5 if call.scaling is None else call.scaling
        with torch.enable_grad():
            _flash_causal_attention(kernel, q, k, v, scale).sum().backward()


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, and the tiled causal matmul and FA3 kernels
    mem-efficient-only global and short sliding calls reach, so no rank compiles or loads one mid-run, and record the
    deterministic mode the graphs compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    cuda = _find_cuda_device(device)
    if cuda is not None and uses_tiled_global_attention():
        _warm_global_layer_kernels(model, dtype=dtype, device=cuda)
    if cuda is not None and uses_short_sliding_attention():
        _warm_short_sliding_kernels(model, dtype=dtype, device=cuda)
    if cuda is not None and dtype == torch.bfloat16 and torch.version.hip is None and uses_fused_global_softmax():
        _warm_global_softmax_kernels(model, device=cuda)
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        q_shape, k_shape = (1, call.heads, seq, call.head_dim), (1, call.kv_heads, seq, call.head_dim)
        v_shape = (1, call.kv_heads, seq, call.v_head_dim)
        for records_grad in (True, False):
            q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
            k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
            v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
            out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
            if records_grad:
                out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
