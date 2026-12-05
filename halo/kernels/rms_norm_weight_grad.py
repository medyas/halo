"""torch's fused RMSNorm weight gradient, bit for bit, as Halo's fused norm kernels call it. Where torch runs its
single-pass kernel (32 columns by 32 thread rows, each thread chaining 8 rows of every 256-row tile) on a handful of
blocks, a Triton kernel runs the same chains over many programs and sums each column in torch's shuffle order; any
other shape, and a form the load-time self-check finds off torch's bits, runs torch's own kernel."""

import functools
import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.raw_bits import same_bits

logger = logging.getLogger(__name__)

# A row count for each tile shape and grid alignment torch's weight-gradient kernel picks: it switches at 64, 128 and
# 256 rows, splits the rows past 65,536 and aligns its grid to its tile, each a kernel of its own to load at warm-up.
_WARM_ROWS = (8, 9, 64, 65, 128, 129, 256, 257, 65792, 65793)
# torch's single-pass kernel: 32 chains per column, each over 8 consecutive rows of every 256-row tile. It takes
# every row count from one tile up, except past 65,536 rows of a norm too narrow to fill half the GPU.
_LANES = 32
_TILE_ROWS = 256
_SPLIT_ROWS = 64 * 1024
# 32-column tiles from which one program per tile, holding all 32 chains of its columns, fills the GPU.
_WIDE_TILES = 64
# The self-check's rows: past a full unrolled group of tiles at either tiling, ending in a partial tile.
_PROBE_ROWS = 17 * _TILE_ROWS + 37
_SPECIALIZED_ALIGNMENT = 16

# Each (device, compute dtype, width) the self-check holds to torch's bits: only these take the Triton kernel.
_verified_forms: set[tuple[torch.device, torch.dtype, int]] = set()
# A narrow norm's per-tile arrival counters, zero between launches, one buffer per stream as launches on a stream run
# in order.
_tile_counters: dict[torch.cuda.Stream, torch.Tensor] = {}


class _Tiling(NamedTuple):
    """Chains of each column one program holds (32: all, summing its columns itself), the 256-row tiles each loop
    step loads, and warps."""

    chains: int
    unroll: int
    warps: int


_WIDE = _Tiling(chains=_LANES, unroll=4, warps=8)
_NARROW = _Tiling(chains=1, unroll=16, warps=1)


@triton.jit
def _pair_halves(acc, HALF: tl.constexpr, COLUMNS: tl.constexpr):
    """Row ``y`` plus row ``y + HALF`` of a ``[2 * HALF, COLUMNS]`` tile: one level of torch's xor shuffle."""
    low, high = tl.split(tl.permute(tl.reshape(acc, (2, HALF, COLUMNS)), (1, 2, 0)))
    return low + high


@triton.jit
def _column_sums(acc, COLUMNS: tl.constexpr):
    """``[32, COLUMNS]`` chains to ``[COLUMNS]`` column sums, chain ``y`` with ``y + 16``, then ``y + 8``, down to 1."""
    acc = _pair_halves(acc, 16, COLUMNS)
    acc = _pair_halves(acc, 8, COLUMNS)
    acc = _pair_halves(acc, 4, COLUMNS)
    acc = _pair_halves(acc, 2, COLUMNS)
    return tl.reshape(_pair_halves(acc, 1, COLUMNS), (COLUMNS,))


@triton.jit
def _chain_row(grad_ptr, x_ptr, rstd_ptr, acc, row0, chains, cols, rows, WIDTH: tl.constexpr, MASKED: tl.constexpr):
    """Each chain's next term, ``grad * x`` times its row's rstd added in one fused multiply-add, as nvcc contracts
    torch's ``sum += dy * x * rstd``. A row past the end adds ``+0.0`` as torch's bounds-checked tile does."""
    row = row0 + chains * 8
    offsets = row.to(tl.int64)[:, None] * WIDTH + cols[None, :]
    if MASKED:
        inside = row < rows
        grad = tl.load(grad_ptr + offsets, mask=inside[:, None], other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offsets, mask=inside[:, None], other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row, mask=inside, other=0.0)
    else:
        grad = tl.load(grad_ptr + offsets).to(tl.float32)
        x = tl.load(x_ptr + offsets).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
    return tl.fma(grad * x, rstd[:, None], acc)


@triton.jit
def _chain_tile(grad_ptr, x_ptr, rstd_ptr, acc, tile, chains, cols, rows, WIDTH: tl.constexpr, MASKED: tl.constexpr):
    for i in tl.static_range(8):
        acc = _chain_row(grad_ptr, x_ptr, rstd_ptr, acc, tile * 256 + i, chains, cols, rows, WIDTH, MASKED)
    return acc


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["rstd_ptr"])
def _weight_grad_kernel(
    grad_ptr, x_ptr, rstd_ptr, partial_ptr, counter_ptr, out_ptr, rows,
    WIDTH: tl.constexpr, CHAINS: tl.constexpr, UNROLL: tl.constexpr,
):  # fmt: skip
    # Program (tile, group) runs chains [group * CHAINS, +CHAINS) of the tile's 32 columns over every row tile in order.
    tile_id = tl.program_id(0)
    chains = tl.program_id(1) * CHAINS + tl.arange(0, CHAINS)
    cols = tile_id * 32 + tl.arange(0, 32)
    acc = tl.zeros([CHAINS, 32], tl.float32)
    full = rows // 256
    groups = full // UNROLL
    for group in range(groups):
        for step in tl.static_range(UNROLL):
            acc = _chain_tile(grad_ptr, x_ptr, rstd_ptr, acc, group * UNROLL + step, chains, cols, rows, WIDTH, False)
    for tile in range(groups * UNROLL, full):
        acc = _chain_tile(grad_ptr, x_ptr, rstd_ptr, acc, tile, chains, cols, rows, WIDTH, False)
    if full * 256 < rows:
        acc = _chain_tile(grad_ptr, x_ptr, rstd_ptr, acc, full, chains, cols, rows, WIDTH, True)
    if CHAINS == 32:
        tl.store(out_ptr + cols, _column_sums(acc, 32).to(out_ptr.dtype.element_ty))
    else:
        # The tile's last program to arrive sums its columns over every program's chains.
        tl.store(partial_ptr + chains[:, None] * WIDTH + cols[None, :], acc)
        tl.debug_barrier()
        arrivals = tl.atomic_add(counter_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
        if arrivals == 32 // CHAINS - 1:
            lanes = tl.arange(0, 32)
            tile_chains = tl.load(partial_ptr + lanes[:, None] * WIDTH + cols[None, :], cache_modifier=".cg")
            tl.store(out_ptr + cols, _column_sums(tile_chains, 32).to(out_ptr.dtype.element_ty))
            tl.atomic_xchg(counter_ptr + tile_id, 0, sem="relaxed", scope="gpu")


@functools.cache
def _half_the_gpu(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count // 2


def _is_aligned(tensor: torch.Tensor) -> bool:
    return tensor.data_ptr() % _SPECIALIZED_ALIGNMENT == 0


def _takes_kernel(grad: torch.Tensor, x: torch.Tensor, width: int) -> bool:
    """Whether torch would run its single-pass kernel on these ``[rows, width]`` rows and the self-check holds the
    Triton kernel to it on their form; a row base off the alignment the compiled binary assumes keeps torch's."""
    if (x.device, x.dtype, width) not in _verified_forms:
        return False
    rows = x.shape[0]
    if rows < _TILE_ROWS or (rows > _SPLIT_ROWS and width // _LANES < _half_the_gpu(x.device)):
        return False
    return grad.is_contiguous() and x.is_contiguous() and _is_aligned(grad) and _is_aligned(x)


def _tile_counter(device: torch.device) -> torch.Tensor:
    stream = torch.cuda.current_stream(device)
    counter = _tile_counters.get(stream)
    if counter is None:
        counter = _tile_counters[stream] = torch.zeros(_WIDE_TILES, device=device, dtype=torch.int32)
    return counter


def _weight_grad(grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, width: int) -> torch.Tensor:
    """The Triton kernel over contiguous ``[rows, width]`` rows, ``width`` a multiple of 32, in their dtype."""
    rows = x.shape[0]
    tiles = width // _LANES
    out = torch.empty(width, device=x.device, dtype=x.dtype)
    if tiles >= _WIDE_TILES:
        tiling, partial, counter = _WIDE, out, out
    else:
        tiling = _NARROW
        partial = torch.empty(_LANES, width, device=x.device, dtype=torch.float32)
        counter = _tile_counter(x.device)
    _weight_grad_kernel[(tiles, _LANES // tiling.chains)](
        grad, x, rstd.reshape(-1), partial, counter, out, rows, WIDTH=width, CHAINS=tiling.chains, UNROLL=tiling.unroll,
        num_warps=tiling.warps, num_stages=1, enable_fp_fusion=False,
    )  # fmt: skip
    return out


def rms_norm_weight_grad(
    normed_grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor, width: int
) -> torch.Tensor:
    """torch's fused RMSNorm weight gradient of the norm's output gradient over rows of ``width``, in the dtype Gemma's
    casting gives it: the input's where the weight shares it, else fp32 over upcast copies, then the weight's."""
    compute = x.dtype if weight.dtype == x.dtype else torch.float32
    rows = (-1, width)
    normed_grad = normed_grad.reshape(rows).to(compute)
    x = x.reshape(rows).to(compute)
    if _takes_kernel(normed_grad, x, width):
        return _weight_grad(normed_grad, x, rstd, width).to(weight.dtype)
    _, grad = torch.ops.aten._fused_rms_norm_backward(
        normed_grad, x, [width], rstd.reshape(-1, 1), weight.to(compute), [False, True]
    )
    return grad.to(weight.dtype)


def _kernel_mismatch(device: torch.device, dtype: torch.dtype, width: int) -> str | None:
    """The first of ``dtype`` and fp32 at which the Triton kernel's raw bits differ from torch's kernel on a seeded
    probe of ``width``, or ``None``: fp32 holds every chain and the tree to torch's sums before any rounding hides
    them."""
    generator = torch.Generator().manual_seed(0)
    grad = torch.randn(_PROBE_ROWS, width, generator=generator)
    grad *= 10 ** (2 * torch.randn(_PROBE_ROWS, 1, generator=generator))
    x = torch.randn(_PROBE_ROWS, width, generator=generator) * 10 ** (0.5 * torch.randn(width, generator=generator))
    rstd = (3 * torch.rand(_PROBE_ROWS, generator=generator) + 0.01).to(device)
    for form in dict.fromkeys((dtype, torch.float32)):
        probe_grad, probe_x = grad.to(device=device, dtype=form), x.to(device=device, dtype=form)
        got = _weight_grad(probe_grad, probe_x, rstd, width)
        _, want = torch.ops.aten._fused_rms_norm_backward(
            probe_grad, probe_x, [width], rstd.view(-1, 1), torch.ones(width, device=device, dtype=form),
            [False, True],
        )  # fmt: skip
        if not same_bits(got, want):
            return str(form)
    return None


def _verify_kernel(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the Triton kernel for ``dtype`` rows of ``width`` and admit the form if the self-check passes, else warn
    and leave it on torch's kernel."""
    # The key carries the index a call's tensors do.
    form = (torch.empty(0, device=device).device, dtype, width)
    if form in _verified_forms or width % _LANES or not env_flag("HALO_NORM_WEIGHT_GRAD_KERNEL", True):
        return
    stage = _kernel_mismatch(device, dtype, width)
    if stage is None:
        _verified_forms.add(form)
        return
    logger.warning(
        "The RMSNorm weight-gradient kernel's %s bits differ from torch's on %s at width %d: those norms keep torch's "
        "weight-gradient kernel, exact and slower.",
        stage,
        device,
        width,
    )


def warm_rms_norm_weight_grad(device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, width: int) -> None:
    """Load every form of torch's weight-gradient kernel rows of ``width`` in ``dtype`` reach, then compile the Triton
    kernel for their compute dtype and hold it to torch's bits. Rank-local."""
    weight = torch.zeros(width, device=device, dtype=weight_dtype)
    for rows in _WARM_ROWS:
        x = torch.zeros(rows, width, device=device, dtype=dtype)
        rms_norm_weight_grad(x, x, torch.ones(rows, device=device), weight, width)
    _verify_kernel(device, dtype if weight_dtype == dtype else torch.float32, width)
