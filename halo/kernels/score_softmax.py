"""torch's fp32 softmax over attention scores, bit for bit, with the passes around it in matmul attention fused in: the
scale, the causal or boolean mask fill and the bf16 cast forward; the upcast, softmax backward, mask fill, scale and
downcast backward. Each pass follows torch 2.11's CUDA kernel for the row length: its reduction tree, libdevice's
``expf`` without flush-to-zero and IEEE division."""

import torch
import triton
import triton.language as tl

# libdevice's ``__nv_expf`` on its non-flush-to-zero branch, as nvcc builds torch's softmax. Triton links libdevice
# flushing subnormals to zero, and its own ``exp`` is a bare ``ex2.approx``.
_EXPF_PTX = tl.constexpr("""{
.reg .f32 t, j, d, v, e, s;
.reg .b32 b;
fma.rn.f32 t, $1, 0f3BBB989D, 0f3F000000;
max.f32 t, t, 0f00000000;
min.f32 t, t, 0f3F800000;
fma.rm.f32 j, t, 0f437C0000, 0f4B400001;
sub.rn.f32 d, j, 0f4B40007F;
neg.f32 d, d;
fma.rn.f32 v, $1, 0f3FB8AA3B, d;
fma.rn.f32 v, $1, 0f32A57060, v;
mov.b32 b, j;
shl.b32 b, b, 23;
mov.b32 s, b;
ex2.approx.ftz.f32 e, v;
mul.rn.f32 $0, e, s;
}""")
_LOWEST = tl.constexpr(-3.4028234663852886e38)  # torch.finfo(torch.float32).min, the masked_fill value

# torch's forward takes its one-warp-per-row kernel up to this many keys and its register kernel (1,024 threads, up to
# nine scores each) past it; its backward's warp kernel stops at 1,024 keys, past which the shared-memory kernel needs
# a multiple of four. Under 32 keys a warp kernel runs fewer lanes.
_WARP_FORWARD_MAX_KEYS = 2048
_WARP_BACKWARD_MAX_KEYS = 1024
_MIN_KEYS = 32
_MAX_KEYS = 9216
_FORWARD_BLOCK_THREADS = 1024
# Rows a warp-kernel program serves, one per warp.
_WARP_ROWS = 4
# Probe rows lengths reaching every kernel form: warp/warp, warp/128-thread, warp/256-thread, register/512-thread.
_PROBE_KEYS = (96, 1028, 1536, 2560)
_PROBE_GROUP = 2

_INT_ARGS = ["n_rows", "n_keys", "q_len", "group", "kv_heads", "s_batch", "s_kv", "s_group", "s_query", "s_key"]


@triton.jit
def _expf(x):
    return tl.inline_asm_elementwise(_EXPF_PTX, "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_rn(a, b):
    """IEEE division: Triton's ``/`` on fp32 is ``div.full``, and libdevice's ``div_rn`` flushes subnormals."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _negate(x):
    """``-x`` by its sign bit, so ``-(+0)`` is ``-0``: Triton may lower a unary minus to a subtraction from ``+0``."""
    return tl.inline_asm_elementwise("neg.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _halve(x, ROWS: tl.constexpr, HALF: tl.constexpr):
    """``[ROWS, 2 * HALF]`` to ``[ROWS, HALF]``, lane ``i`` plus lane ``i + HALF``: one step of a warp shuffle tree. A
    sum over a pair is that one addition; a split there would replicate the whole tree in every thread's registers."""
    return tl.sum(tl.reshape(x, [ROWS, 2, HALF]), axis=1)


@triton.jit
def _warp_sum(x, ROWS: tl.constexpr):
    """``[ROWS, 32]`` to ``[ROWS]``: what a shuffle-down or butterfly warp sum leaves in lane 0."""
    x = _halve(x, ROWS, 16)
    x = _halve(x, ROWS, 8)
    x = _halve(x, ROWS, 4)
    x = _halve(x, ROWS, 2)
    x = _halve(x, ROWS, 1)
    return tl.reshape(x, [ROWS])


@triton.jit
def _row_sums(partials, ROWS: tl.constexpr, LANES: tl.constexpr):
    """Each row's per-thread partials ``[ROWS, LANES]`` summed as torch does: a warp sum for a warp kernel, else (one
    row) torch's ``BlockReduce``: each warp's sum, then the first warp's over those, its lanes past the last warp
    holding zero."""
    if LANES == 32:
        sums = _warp_sum(partials, ROWS)
    else:
        WARPS: tl.constexpr = LANES // 32
        sums = _warp_sum(tl.reshape(partials, [WARPS, 32]), WARPS)
        if WARPS < 32:
            sums = sums + 0.0
        sums = tl.reshape(sums, [1, WARPS])
        if WARPS >= 32:
            sums = _halve(sums, 1, 16)
        if WARPS >= 16:
            sums = _halve(sums, 1, 8)
        if WARPS >= 8:
            sums = _halve(sums, 1, 4)
        sums = _halve(sums, 1, 2)
        sums = tl.reshape(_halve(sums, 1, 1), [1])
    return sums


@triton.jit
def _accumulate(partials, terms, ROWS: tl.constexpr, LANES: tl.constexpr, VEC: tl.constexpr):
    """Adds each thread's ``VEC`` consecutive ``terms`` (``[ROWS, LANES * VEC]``) to its partial, in order."""
    if VEC == 1:
        partials = partials + terms
    else:
        even, odd = tl.split(tl.reshape(terms, [ROWS, LANES, 2, 2]))
        first, third = tl.split(even)
        second, fourth = tl.split(odd)
        partials = (((partials + first) + second) + third) + fourth
    return partials


@triton.jit
def _mask_rows(mask_ptr, rows, q_len, group, kv_heads, s_batch, s_kv, s_group, s_query):
    """Each score row's mask row: rows run over (batch, KV head, group member, query)."""
    query = rows % q_len
    head = rows // q_len
    member = head % group
    head = head // group
    return mask_ptr + (head // kv_heads) * s_batch + (head % kv_heads) * s_kv + member * s_group + query * s_query


@triton.jit
def _allowed(keys, in_row, limit, mask_rows, s_key, CAUSAL: tl.constexpr):
    if CAUSAL:
        return keys < limit[:, None]
    return tl.load(mask_rows[:, None] + keys * s_key, mask=in_row, other=0) != 0


@triton.jit
def _filled_scores(row_scores, keys, in_row, allowed, scale, HAS_SCALE: tl.constexpr):
    """The scores as torch's softmax reads them: scaled where allowed, fp32's lowest where masked, -inf past the row
    (the warp kernel's padding)."""
    x = tl.load(row_scores + keys, mask=in_row & allowed, other=_LOWEST)
    if HAS_SCALE:
        x = tl.where(allowed, x * scale, x)
    return tl.where(in_row, x, float("-inf"))


@triton.jit(do_not_specialize=_INT_ARGS, do_not_specialize_on_alignment=["mask_ptr"])
def _softmax_forward_kernel(
    scores_ptr,
    weights_ptr,
    mask_ptr,
    n_rows,
    n_keys,
    q_len,
    group,
    kv_heads,
    s_batch,
    s_kv,
    s_group,
    s_query,
    s_key,
    scale,
    CAUSAL: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    LANES: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < n_rows
    lanes = tl.arange(0, LANES)
    row_scores = scores_ptr + rows[:, None] * n_keys
    row_weights = weights_ptr + rows[:, None] * n_keys
    limit = rows % q_len + 1
    mask_rows = _mask_rows(mask_ptr, rows, q_len, group, kv_heads, s_batch, s_kv, s_group, s_query)
    reach = tl.max(tl.where(live, limit, 0)) if CAUSAL else n_keys

    # The maximum is exact in any order; a causal row's masked keys add fp32's lowest unread.
    row_max = tl.full([ROWS, LANES], float("-inf"), tl.float32)
    for start in range(0, reach, LANES):
        keys = start + lanes[None, :]
        in_row = (keys < n_keys) & live[:, None]
        allowed = _allowed(keys, in_row, limit, mask_rows, s_key, CAUSAL)
        row_max = tl.maximum(row_max, _filled_scores(row_scores, keys, in_row, allowed, scale, HAS_SCALE))
    row_max = tl.max(row_max, axis=1)
    if CAUSAL:
        row_max = tl.maximum(row_max, tl.where(limit < n_keys, _LOWEST, float("-inf")))
        # A masked key adds exp(lowest - max) == +0 to a sum that is never -0, unless the max is the lowest itself.
        reach = tl.max(tl.where(live, tl.where(row_max == _LOWEST, n_keys, limit), 0))

    # Thread ``t`` of torch's kernel sums keys t, t + LANES, ... in order, then the warp or block tree.
    partials = tl.zeros([ROWS, LANES], tl.float32)
    for start in range(0, reach, LANES):
        keys = start + lanes[None, :]
        in_row = (keys < n_keys) & live[:, None]
        allowed = _allowed(keys, in_row, limit, mask_rows, s_key, CAUSAL)
        x = _filled_scores(row_scores, keys, in_row, allowed, scale, HAS_SCALE)
        partials = partials + tl.where(in_row, _expf(x - row_max[:, None]), 0.0)
    total = tl.broadcast_to(_row_sums(partials, ROWS, LANES)[:, None], [ROWS, LANES])

    # The probabilities overwrite the scores, which this program alone reads.
    end = tl.cdiv(reach, LANES) * LANES
    for start in range(0, end, LANES):
        keys = start + lanes[None, :]
        in_row = (keys < n_keys) & live[:, None]
        allowed = _allowed(keys, in_row, limit, mask_rows, s_key, CAUSAL)
        x = _filled_scores(row_scores, keys, in_row, allowed, scale, HAS_SCALE)
        probs = _div_rn(_expf(x - row_max[:, None]), total)
        tl.store(row_scores + keys, probs, mask=in_row)
        tl.store(row_weights + keys, probs.to(weights_ptr.dtype.element_ty), mask=in_row)
    zeros = tl.zeros([ROWS, LANES], tl.float32)
    for start in range(end, n_keys, LANES):
        keys = start + lanes[None, :]
        in_row = (keys < n_keys) & live[:, None]
        tl.store(row_scores + keys, zeros, mask=in_row)
        tl.store(row_weights + keys, zeros.to(weights_ptr.dtype.element_ty), mask=in_row)


@triton.jit(do_not_specialize=_INT_ARGS, do_not_specialize_on_alignment=["mask_ptr"])
def _softmax_backward_kernel(
    grad_ptr,
    probs_ptr,
    out_ptr,
    mask_ptr,
    n_rows,
    n_keys,
    q_len,
    group,
    kv_heads,
    s_batch,
    s_kv,
    s_group,
    s_query,
    s_key,
    scale,
    CAUSAL: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    LANES: tl.constexpr,
    VEC: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < n_rows
    chunk = tl.arange(0, LANES * VEC)
    row_grad = grad_ptr + rows[:, None] * n_keys
    row_probs = probs_ptr + rows[:, None] * n_keys
    row_out = out_ptr + rows[:, None] * n_keys
    limit = rows % q_len + 1
    mask_rows = _mask_rows(mask_ptr, rows, q_len, group, kv_heads, s_batch, s_kv, s_group, s_query)
    # Past a causal row's diagonal the probabilities are +0, so each product is a zero that leaves a sum started at
    # +0 unchanged; a boolean mask's rows sum every key, as torch's kernel does before the mask fill.
    reach = tl.max(tl.where(live, limit, 0)) if CAUSAL else n_keys
    step = LANES * VEC

    partials = tl.zeros([ROWS, LANES], tl.float32)
    for start in range(0, reach, step):
        keys = start + chunk[None, :]
        summed = (keys < n_keys) & live[:, None]
        if CAUSAL:
            summed = summed & (keys < limit[:, None])
        grad = tl.load(row_grad + keys, mask=summed, other=0.0).to(tl.float32)
        probs = tl.load(row_probs + keys, mask=summed, other=0.0)
        partials = _accumulate(partials, grad * probs, ROWS, LANES, VEC)
    total = tl.broadcast_to(_row_sums(partials, ROWS, LANES)[:, None], [ROWS, LANES * VEC])

    end = tl.cdiv(reach, step) * step
    for start in range(0, end, step):
        keys = start + chunk[None, :]
        in_row = (keys < n_keys) & live[:, None]
        allowed = _allowed(keys, in_row, limit, mask_rows, s_key, CAUSAL)
        grad = tl.load(row_grad + keys, mask=in_row & allowed, other=0.0).to(tl.float32)
        probs = tl.load(row_probs + keys, mask=in_row & allowed, other=0.0)
        # nvcc contracts torch's ``grad * probs - probs * sum`` epilogue into one fma, signed zeros included.
        score_grad = tl.where(allowed, tl.fma(_negate(probs), total, grad * probs), 0.0)
        if HAS_SCALE:
            score_grad = score_grad * scale
        tl.store(row_out + keys, score_grad.to(out_ptr.dtype.element_ty), mask=in_row)
    zeros = tl.zeros([ROWS, LANES * VEC], tl.float32)
    for start in range(end, n_keys, step):
        keys = start + chunk[None, :]
        tl.store(row_out + keys, zeros.to(out_ptr.dtype.element_ty), mask=(keys < n_keys) & live[:, None])


def supports_score_softmax(n_keys: int) -> bool:
    """Whether torch's softmax over rows of ``n_keys`` fp32 scores runs kernels reproduced here: 32 to 9,216 keys, a
    multiple of four past 1,024."""
    return _MIN_KEYS <= n_keys <= _MAX_KEYS and (n_keys <= _WARP_BACKWARD_MAX_KEYS or n_keys % 4 == 0)


def _backward_threads(n_keys: int) -> int:
    """The block of torch's shared-memory softmax backward (``SoftMax_getBlockSize`` at four scores per load)."""
    width = min(n_keys // 4, 1024) // 2
    threads = 1
    while threads < width:
        threads *= 2
    return max(threads, 32)


def _mask_args(mask: torch.Tensor | None, scores: torch.Tensor, q_len: int) -> tuple:
    """The pointer, ``q_len, group, kv_heads`` and five strides the kernels read a mask through."""
    if mask is None:
        return (scores, q_len, 1, 1, 0, 0, 0, 0, 0)
    _, kv_heads, group, mask_q_len, _ = mask.shape
    if mask_q_len != q_len:
        raise ValueError(f"score softmax: a mask over {mask_q_len} queries for {q_len}")
    return (mask, q_len, group, kv_heads, *mask.stride())


def _check_rows(name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    if tensor.dtype != dtype or not tensor.is_contiguous() or not supports_score_softmax(tensor.shape[-1]):
        raise ValueError(
            f"{name} takes contiguous {dtype} rows of a length supports_score_softmax accepts, not {tensor.dtype} "
            f"{tuple(tensor.shape)}"
        )


def score_softmax_forward(scores: torch.Tensor, mask: torch.Tensor | None, q_len: int, scale: float) -> torch.Tensor:
    """Overwrites the fp32 ``scores`` (rows over batch, KV head, group member and query) with
    ``softmax(masked_fill(scores * scale, ~allowed, lowest))`` and returns its bf16 copy, both bitwise torch's.
    ``mask`` is ``None`` for causal (query ``q`` of ``q_len`` allows keys up to ``q``) or a boolean
    ``[batch, kv_heads, group, q_len, keys]`` view, True allowed; ``scale`` is positive."""
    _check_rows("score_softmax_forward", scores, torch.float32)
    n_keys = scores.shape[-1]
    n_rows = scores.numel() // n_keys
    weights = torch.empty(scores.shape, dtype=torch.bfloat16, device=scores.device)
    if n_keys <= _WARP_FORWARD_MAX_KEYS:
        rows, lanes, warps = _WARP_ROWS, 32, _WARP_ROWS
    else:
        rows, lanes, warps = 1, _FORWARD_BLOCK_THREADS, 8
    pointer, *geometry = _mask_args(mask, scores, q_len)
    _softmax_forward_kernel[(triton.cdiv(n_rows, rows),)](
        scores,
        weights,
        pointer,
        n_rows,
        n_keys,
        *geometry,
        scale,
        CAUSAL=mask is None,
        HAS_SCALE=scale != 1.0,
        ROWS=rows,
        LANES=lanes,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return weights


def score_softmax_backward(
    grad_weights: torch.Tensor, probs: torch.Tensor, mask: torch.Tensor | None, q_len: int, scale: float
) -> torch.Tensor:
    """The bf16 gradient of the pre-scale scores from the bf16 weights' gradient and the saved fp32 probabilities, as
    torch's upcast, ``_softmax_backward_data``, mask fill, scale and downcast give it; arguments as
    :func:`score_softmax_forward`."""
    _check_rows("score_softmax_backward", probs, torch.float32)
    grad_weights = grad_weights.contiguous()
    if grad_weights.dtype != torch.bfloat16 or grad_weights.shape != probs.shape:
        raise ValueError(f"score_softmax_backward: a {grad_weights.dtype} gradient {tuple(grad_weights.shape)}")
    n_keys = probs.shape[-1]
    n_rows = probs.numel() // n_keys
    out = torch.empty_like(grad_weights)
    if n_keys <= _WARP_BACKWARD_MAX_KEYS:
        rows, lanes, vec, warps = _WARP_ROWS, 32, 1, _WARP_ROWS
    else:
        lanes = _backward_threads(n_keys)
        rows, vec, warps = 1, 4, max(4, lanes // 64)
    pointer, *geometry = _mask_args(mask, probs, q_len)
    _softmax_backward_kernel[(triton.cdiv(n_rows, rows),)](
        grad_weights,
        probs,
        out,
        pointer,
        n_rows,
        n_keys,
        *geometry,
        scale,
        CAUSAL=mask is None,
        HAS_SCALE=scale != 1.0,
        ROWS=rows,
        LANES=lanes,
        VEC=vec,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    integer = torch.int32 if a.element_size() == 4 else torch.int16
    return a.dtype == b.dtype and torch.equal(a.view(integer), b.view(integer))


def _stock_softmax(
    scores: torch.Tensor, allowed: torch.Tensor, scale: float, cotangent: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """torch's ops between matmul attention's two GEMMs over ``[1, 1, group, q_len, keys]`` scores: probabilities,
    bf16 weights and the bf16 gradient of the scores for ``cotangent``."""
    leaf = scores.detach().clone().requires_grad_()
    x = leaf.clone()
    if scale != 1.0:
        x.mul_(scale)
    probs = torch.softmax(x.masked_fill(~allowed, torch.finfo(torch.float32).min), dim=-1)
    weights = probs.to(torch.bfloat16)
    (grad,) = torch.autograd.grad(weights, leaf, cotangent)
    return probs, weights, grad.to(torch.bfloat16)


def find_score_softmax_mismatch(device: torch.device, scale: float) -> str | None:
    """Runs every kernel form at ``scale``, which compiles each, on seeded scores against torch's own ops, and returns
    the first that differs in a bit (``"<keys>-key <causal|masked> <stage>"``), or ``None``. Rank-local."""
    generator = torch.Generator().manual_seed(0)
    for n_keys in _PROBE_KEYS:
        shape = (1, 1, _PROBE_GROUP, n_keys, n_keys)
        # Rows from 0.1x to 100x a unit spread, so exponentials reach subnormals and zero.
        spread = 10 ** (3 * torch.rand(*shape[:-1], 1, generator=generator) - 1)
        scores = (torch.randn(shape, generator=generator) * spread).to(device)
        cotangent = torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16)
        packed = torch.rand(n_keys, n_keys, generator=generator) < 0.7
        packed[: n_keys // 8] = False  # wholly masked rows softmax to uniform
        causal = torch.ones(n_keys, n_keys, dtype=torch.bool).tril()
        for name, allowed, mask in (("causal", causal, None), ("masked", packed, packed.to(device).expand(shape))):
            want = _stock_softmax(scores, allowed.to(device), scale, cotangent)
            probs = scores.clone()
            weights = score_softmax_forward(probs.view(1, -1, n_keys), mask, n_keys, scale)
            grad = score_softmax_backward(
                cotangent.view(1, -1, n_keys), probs.view(1, -1, n_keys), mask, n_keys, scale
            )
            for stage, got, expected in zip(
                ("probabilities", "weights", "score gradient"), (probs, weights, grad), want, strict=True
            ):
                if not _same_bits(got.view(shape), expected):
                    return f"{n_keys}-key {name} {stage}"
    return None
