"""Per-tensor L2 norms of a bf16 tensor list on CUDA, bit for bit what ``torch._foreach_norm(tensors, dtype=float32)``
computes there (torch 2.11's LpNormFunctor and lpnorm_cleanup): one launch per lane mapping over every chunk of every
tensor and one cleanup launch, where torch launches once per 320 chunks. Any other list, a GPU whose first-call
self-check finds the kernels off torch's bits, or ``HALO_GRAD_NORM_KERNEL=0`` takes torch's own op."""

import functools
import logging

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.log import warn_once

logger = logging.getLogger(__name__)

# torch's multi-tensor geometry (MultiTensorApply.cuh): 65,536-element chunks, each reduced by 512 threads that read
# 4 consecutive lanes per pass, so a pass covers 2,048 elements.
_CHUNK = tl.constexpr(65536)
_THREADS = tl.constexpr(512)
_LANES = tl.constexpr(4)
_PASS = tl.constexpr(2048)
# torch takes its vectorized lane mapping only for an element count of a multiple of 4 and a start aligned to 4 bf16.
_VECTOR_START_BYTES = 8
# The anchor every launch addresses its tensors from, and the start a 16-byte vector load needs.
_ALIGNED_START_BYTES = 16
# Measured on B300 over a 25 GB gradient set: 7.2 TB/s at 4 warps, 6.7 at 8, 3.9 at 16.
_CHUNK_WARPS = 4
_CLEANUP_WARPS = 4
# Self-check element counts, each at its scale: full and partial chunks, a count off torch's vectorized branch, more
# chunks than the cleanup's threads, and squares from below fp32's subnormal floor to overflow.
_PROBE_NUMELS = (5, 2048 * 7 + 12, 65536, 65536 * 2 + 4, 65536 + 3, 513 * 65536)
_PROBE_SCALES = (1e-22, 1e-19, 1.0, 1e3, 1e19, 1.0)
# Lane-mapping classes, one compiled kernel each: (torch's vectorized mapping, 16-byte-aligned start).
_CLASSES = ((True, True), (True, False), (False, False))

# Per device: whether the kernels matched torch's bits on its first fast-path call.
_self_check_verdicts: dict[torch.device, bool] = {}
_refusals_logged: set[torch.device] = set()


@triton.jit
def _halve(values, ROWS: tl.constexpr, COLS: tl.constexpr):
    """``(ROWS, COLS) -> (ROWS, COLS // 2)``: lane ``j`` plus lane ``j + COLS // 2``, one ``WARP_SHFL_DOWN`` step."""
    low, high = tl.split(tl.permute(tl.reshape(values, (ROWS, 2, COLS // 2)), (0, 2, 1)))
    return low + high


@triton.jit
def _block_sum(values):
    """torch's ``BlockReduceSum`` over 512 threads: each warp's shuffle-down tree, then warp 0's over the 16 warp sums
    (its lanes 16 to 31 hold zeros, so their step adds nothing and is skipped)."""
    warps = tl.reshape(values, (16, 32))
    warps = _halve(warps, 16, 32)
    warps = _halve(warps, 16, 16)
    warps = _halve(warps, 16, 8)
    warps = _halve(warps, 16, 4)
    warps = _halve(warps, 16, 2)
    sums = tl.reshape(warps, (1, 16))
    sums = _halve(sums, 1, 16)
    sums = _halve(sums, 1, 8)
    sums = _halve(sums, 1, 4)
    sums = _halve(sums, 1, 2)
    return tl.reshape(sums, (1,))


@triton.jit(do_not_specialize=["num_tensors", "search_levels", "row_base", "partial_base"])
def _chunk_sums_kernel(
    anchor,
    table,
    partials,
    num_tensors,
    search_levels,
    row_base,
    partial_base,
    VECTOR_PATH: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    """One chunk's sum of squares per program, as an LpNormFunctor block leaves it. The table holds, from ``row_base``,
    each tensor's first program, element count and element offset from ``anchor``; a program finds its tensor by binary
    search over the sorted first programs. Thread ``t``'s lane ``i`` reads element ``4t + i`` of each pass on torch's
    vectorized branch and ``t + 512i`` off it, accumulating with fma in pass order."""
    pid = tl.program_id(0)
    table += row_base
    tensor = pid * 0
    for level in range(search_levels):
        probe = tl.minimum(tensor + (1 << (search_levels - level - 1)), num_tensors - 1)
        tensor = tl.where(tl.load(table + probe) <= pid, probe, tensor)
    numel = tl.load(table + num_tensors + tensor)
    offset = tl.load(table + 2 * num_tensors + tensor)
    if ALIGNED:
        offset = tl.multiple_of(offset, 8)
    elif VECTOR_PATH:
        offset = tl.multiple_of(offset, 4)
    chunk = pid - tl.load(table + tensor)
    remaining = numel - chunk * _CHUNK
    lane = tl.arange(0, _PASS)
    if not VECTOR_PATH:
        lane = lane // _LANES + (lane % _LANES) * _THREADS
    chunk_start = anchor + offset + chunk * _CHUNK
    sums = tl.zeros((_PASS,), dtype=tl.float32)
    if remaining >= _CHUNK:
        for step in tl.static_range(_CHUNK // _PASS):
            x = tl.load(chunk_start + step * _PASS + lane).to(tl.float32)
            sums = tl.fma(x, x, sums)
    else:
        for step in range(0, tl.cdiv(remaining, _PASS)):
            index = step * _PASS + lane
            x = tl.load(chunk_start + index, mask=index < remaining, other=0.0).to(tl.float32)
            sums = tl.fma(x, x, sums)
    # Each thread's four lanes in order, as ``val += vals[i]`` adds them.
    even, odd = tl.split(tl.reshape(sums, (_THREADS, 2, 2)))
    lane0, lane2 = tl.split(even)
    lane1, lane3 = tl.split(odd)
    tl.store(partials + partial_base + pid + tl.arange(0, 1), _block_sum(((lane0 + lane1) + lane2) + lane3))


@triton.jit(do_not_specialize=["num_tensors", "row_base"])
def _cleanup_kernel(table, partials, out, num_tensors, row_base):
    """One tensor's norm per program, as lpnorm_cleanup takes it: thread ``t`` adds the tensor's chunk sums ``t``,
    ``t + 512``, ... in order, then the block sum and an IEEE square root. The table holds, from ``row_base``, each
    tensor's first partial and chunk count."""
    tensor = tl.program_id(0)
    table += row_base
    first = tl.load(table + tensor)
    num_chunks = tl.load(table + num_tensors + tensor)
    lane = tl.arange(0, _THREADS)
    sums = tl.zeros((_THREADS,), dtype=tl.float32)
    for step in range(0, tl.cdiv(num_chunks, _THREADS)):
        index = step * _THREADS + lane
        sums = sums + tl.load(partials + first + index, mask=index < num_chunks, other=0.0)
    tl.store(out + tensor + tl.arange(0, 1), tl.sqrt_rn(_block_sum(sums)))


@functools.cache
def _anchor(device: torch.device) -> torch.Tensor:
    anchor = torch.empty(_ALIGNED_START_BYTES // 2, dtype=torch.bfloat16, device=device)
    if anchor.data_ptr() % _ALIGNED_START_BYTES:
        raise RuntimeError(
            f"The tensor-norm kernels address every tensor from a {_ALIGNED_START_BYTES}-byte-aligned anchor, but the "
            f"allocator returned {anchor.data_ptr():#x} on {device}. Set HALO_GRAD_NORM_KERNEL=0 to take torch's norm."
        )
    return anchor


def _class_of(tensor: torch.Tensor) -> tuple[bool, bool]:
    start = tensor.data_ptr()
    vector = tensor.numel() % _LANES.value == 0 and start % _VECTOR_START_BYTES == 0
    return vector, vector and start % _ALIGNED_START_BYTES == 0


def _kernel_l2_norms(tensors: list[torch.Tensor]) -> torch.Tensor:
    device = tensors[0].device
    anchor = _anchor(device)
    chunk = _CHUNK.value
    members: dict[tuple[bool, bool], list[int]] = {}
    for index, tensor in enumerate(tensors):
        if tensor.numel():
            members.setdefault(_class_of(tensor), []).append(index)
    chunks = [-(-tensor.numel() // chunk) for tensor in tensors]
    first_partials = [0] * len(tensors)
    rows: list[int] = []
    launches = []
    num_partials = 0
    for key in _CLASSES:
        indices = members.get(key)
        if not indices:
            continue
        firsts, numels, offsets = [], [], []
        programs = 0
        for index in indices:
            firsts.append(programs)
            numels.append(tensors[index].numel())
            offsets.append((tensors[index].data_ptr() - anchor.data_ptr()) // 2)
            first_partials[index] = num_partials + programs
            programs += chunks[index]
        launches.append((key, len(indices), len(rows), num_partials, programs))
        rows += firsts + numels + offsets
        num_partials += programs
    cleanup_row = len(rows)
    rows += first_partials + chunks
    # A pageable copy would synchronize the stream.
    table = torch.tensor(rows, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    partials = torch.empty(max(num_partials, 1), dtype=torch.float32, device=device)
    out = torch.empty(len(tensors), dtype=torch.float32, device=device)
    for (vector, aligned), count, row, partial_base, programs in launches:
        _chunk_sums_kernel[(programs,)](
            anchor,
            table,
            partials,
            count,
            (count - 1).bit_length(),
            row,
            partial_base,
            VECTOR_PATH=vector,
            ALIGNED=aligned,
            num_warps=_CHUNK_WARPS,
        )
    _cleanup_kernel[(len(tensors),)](table, partials, out, len(tensors), cleanup_row, num_warps=_CLEANUP_WARPS)
    return out


def _probe_tensors(device: torch.device) -> list[torch.Tensor]:
    """Every lane-mapping class, full and partial chunks and squares from overflow to below fp32's subnormal floor,
    drawn from a private generator so the global RNG stream is untouched."""
    generator = torch.Generator(device=device).manual_seed(0)
    probes = []
    for numel, scale in zip(_PROBE_NUMELS, _PROBE_SCALES, strict=True):
        values = (torch.randn(numel + 8, device=device, generator=generator) * scale).to(torch.bfloat16)
        probes += [values[:numel], values[4 : 4 + numel], values[1 : 1 + numel]]
    return probes


def _passes_self_check(device: torch.device) -> bool:
    """Compiles every kernel form, then holds the kernels to torch's bits on the probes. A miss warns once and sends
    the device to torch's op."""
    verdict = _self_check_verdicts.get(device)
    if verdict is None:
        probes = _probe_tensors(device)
        want = torch.stack(torch._foreach_norm(probes, dtype=torch.float32)).view(torch.int32)
        verdict = bool(torch.equal(_kernel_l2_norms(probes).view(torch.int32), want))
        _self_check_verdicts[device] = verdict
        if not verdict:
            warn_once(
                logger,
                _refusals_logged,
                device,
                "The tensor-norm kernels differ from torch._foreach_norm's bits on %s, so the gradient clip takes "
                "torch's per-chunk launches (about 3x the GPU time on B300).",
                torch.cuda.get_device_name(device),
            )
    return verdict


def _takes_kernels(tensors: list[torch.Tensor]) -> bool:
    """A list torch would fast-path as one, here all contiguous CUDA bf16 on one device; and outside autograd, which
    the kernels do not record."""
    if not tensors or not env_flag("HALO_GRAD_NORM_KERNEL", True):
        return False
    device = tensors[0].device
    if device.type != "cuda":
        return False
    tracks_grad = torch.is_grad_enabled()
    for tensor in tensors:
        if (
            tensor.device != device
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            or (tracks_grad and tensor.requires_grad)
        ):
            return False
    return _passes_self_check(device)


def tensor_l2_norms(tensors: list[torch.Tensor]) -> torch.Tensor:
    """``torch.stack(torch._foreach_norm(tensors, dtype=torch.float32))``, bit for bit: the fp32 L2 norm of each
    tensor, in order. Raises as torch's op does on a list it refuses."""
    if _takes_kernels(tensors):
        return _kernel_l2_norms(tensors)
    return torch.stack(torch._foreach_norm(tensors, dtype=torch.float32))
