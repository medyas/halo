"""``source[index]`` from a 1-D source, with the backward torch's sorted index-put kernel computes (stride 1, accumulate)
bit for bit: each entry's gradient in its own program. torch gives each run of a sorted index one warp that scans the
run serially, so its time follows the busiest entry (a MoE router's most-routed expert). A form the load-time
self-check finds off torch's bits takes torch's own backward."""

import logging

import torch
import triton
import triton.language as tl

from halo.kernels.raw_bits import same_bits

logger = logging.getLogger(__name__)

# Index runs of these lengths take every path of torch's kernel (fewer than a warp, whole warp passes and a tail), and
# these flattened index counts each size class of torch's stable sort.
_PROBE_RUNS = (1, 5, 31, 32, 33, 64, 95, 500, 3001)
_WARM_COUNTS = (16, 100, 1000, 4096, 4097, 65536, 1 << 20)

# Each (device, dtype, entries) the self-check holds to torch's bits: only these take the kernel's backward.
_verified_forms: set[tuple[torch.device, torch.dtype, int]] = set()
# 0 to entries per (device, key dtype, entries): the run bounds a sorted index is searched for.
_run_starts: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}


@triton.jit
def _warp_sum(acc):
    """A ``[32]`` vector's sum in a warp shuffle tree's order: lane ``y`` plus lane ``y + 16``, then ``y + 8``, down to
    lane 0 plus lane 1. A 2-wide sum is one addition."""
    acc = tl.sum(tl.reshape(acc, (2, 16)), axis=0)
    acc = tl.sum(tl.reshape(acc, (2, 8)), axis=0)
    acc = tl.sum(tl.reshape(acc, (2, 4)), axis=0)
    acc = tl.sum(tl.reshape(acc, (2, 2)), axis=0)
    return tl.sum(acc, axis=0)


@triton.jit(do_not_specialize_on_alignment=["grad_ptr"])
def _index_backward_kernel(bounds_ptr, order_ptr, grad_ptr, out_ptr, UNROLL: tl.constexpr):
    # Entry e's run of n slots, in slot order: lane L chains slots L, L + 32, ... of the whole warp passes from 0.0, a
    # shuffle tree sums the lanes, lane 0 adds the tail in order, and the entry's zeroed gradient adds the total.
    entry = tl.program_id(0)
    start = tl.load(bounds_ptr + entry)
    count = tl.load(bounds_ptr + entry + 1) - start
    passes = count // 32
    lanes = tl.arange(0, 32)
    acc = tl.zeros([32], tl.float32)
    for first in range(0, passes, UNROLL):
        for step in tl.static_range(UNROLL):
            live = first + step < passes
            slot = tl.load(order_ptr + start + (first + step) * 32 + lanes, mask=live, other=0)
            grad = tl.load(grad_ptr + slot, mask=live, other=0.0).to(tl.float32)
            acc = tl.where(live, acc + grad, acc)
    total = _warp_sum(acc)
    tail = start + passes * 32
    for step in tl.static_range(31):
        live = passes * 32 + step < count
        slot = tl.load(order_ptr + tail + step, mask=live, other=0)
        grad = tl.load(grad_ptr + slot, mask=live, other=0.0).to(tl.float32)
        total = tl.where(live, total + grad, total)
    tl.store(out_ptr + entry, (0.0 + total).to(out_ptr.dtype.element_ty))


def _key_dtype(entries: int) -> torch.dtype:
    """The narrowest dtype holding every index: torch's sort of it takes fewer radix passes."""
    if entries <= 1 << 8:
        return torch.uint8
    return torch.int16 if entries <= 1 << 15 else torch.int32


def _run_bounds(sorted_keys: torch.Tensor, entries: int) -> torch.Tensor:
    key = (sorted_keys.device, sorted_keys.dtype, entries)
    starts = _run_starts.get(key)
    if starts is None:
        starts = _run_starts[key] = torch.arange(entries + 1, device=sorted_keys.device).to(sorted_keys.dtype)
    return torch.searchsorted(sorted_keys, starts)


def _index_backward(index: torch.Tensor, grad: torch.Tensor, entries: int) -> torch.Tensor:
    """torch's gradient of ``source[index]`` for a 1-D source of ``entries``, from the output's ``grad``."""
    sorted_keys, order = torch.sort(index.reshape(-1).to(_key_dtype(entries)), stable=True)
    out = torch.empty(entries, device=grad.device, dtype=grad.dtype)
    _index_backward_kernel[(entries,)](
        _run_bounds(sorted_keys, entries), order, grad.reshape(-1).contiguous(), out, UNROLL=8, num_warps=1,
        enable_fp_fusion=False,
    )  # fmt: skip
    return out


class _IndexGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, index):
        ctx.save_for_backward(index)
        ctx.entries = source.numel()
        return source[index]

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        return _index_backward(index, grad, ctx.entries), None


def index_gather(source: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``source[index]`` for a 1-D ``source`` and an integer ``index`` with every value in ``[0, len(source))``; its
    backward is torch's bit for bit, on the kernel where the warm-up admitted the form."""
    # By exact type: a tensor subclass (a DTensor shard) indexes by its own rules.
    if type(source) in (torch.Tensor, torch.nn.Parameter) and (source.device, source.dtype, source.numel()) in (
        _verified_forms
    ):
        return _IndexGather.apply(source, index)
    return source[index]


def _probe_index(entries: int, device: torch.device) -> torch.Tensor:
    """Runs of every length the kernel's paths split on, over entries in a scrambled order and slots interleaved."""
    generator = torch.Generator().manual_seed(0)
    lengths = [_PROBE_RUNS[e % len(_PROBE_RUNS)] if e % 3 else 0 for e in range(entries)]
    keys = torch.repeat_interleave(torch.arange(entries), torch.tensor(lengths))
    return keys[torch.randperm(keys.numel(), generator=generator)].to(device)


def _kernel_mismatch(device: torch.device, dtype: torch.dtype, entries: int) -> str | None:
    """The first of ``dtype`` and fp32 at which the kernel's raw bits differ from torch's backward on a seeded probe,
    or ``None``: fp32 holds the lanes' chains and the tree to torch's sums before a narrower rounding hides them."""
    index = _probe_index(entries, device)
    generator = torch.Generator().manual_seed(1)
    grad = torch.randn(index.shape, generator=generator) * 10 ** (2 * torch.randn(index.shape, generator=generator))
    grad[::7] = -0.0
    for form in dict.fromkeys((dtype, torch.float32)):
        probe_grad = grad.to(device=device, dtype=form)
        source = torch.zeros(entries, device=device, dtype=form, requires_grad=True)
        (want,) = torch.autograd.grad(source[index], source, probe_grad)
        if not same_bits(_index_backward(index, probe_grad, entries), want):
            return str(form)
    return None


def warm_index_gather(device: torch.device, dtype: torch.dtype, entries: int) -> None:
    """Compile the backward for a ``dtype`` source of ``entries``, load torch's sort for every index count's size
    class, and admit the form if the self-check passes, else warn and leave it on torch's backward. Rank-local."""
    form = (torch.empty(0, device=device).device, dtype, entries)
    if form in _verified_forms:
        return
    stage = _kernel_mismatch(device, dtype, entries)
    if stage is not None:
        logger.warning(
            "The index-gather backward's %s bits differ from torch's on %s for %d entries: that gather keeps torch's "
            "backward, exact and slower.",
            stage,
            device,
            entries,
        )
        return
    for count in _WARM_COUNTS:
        index = torch.arange(count, device=device) % entries
        _index_backward(index, torch.zeros(count, device=device, dtype=dtype), entries)
    _verified_forms.add(form)
