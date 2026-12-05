"""torch's own fused RMSNorm weight-gradient kernel, as Halo's fused norm kernels call it: their weight gradients are
torch's bits by construction, and its warm-up loads every form a step's row count can select."""

import torch

# A row count for each tile shape and grid alignment torch's weight-gradient kernel picks: it switches at 64, 128 and
# 256 rows, splits the rows past 65,536 and aligns its grid to its tile, each a kernel of its own to load at warm-up.
_WARM_ROWS = (8, 9, 64, 65, 128, 129, 256, 257, 65792, 65793)


def rms_norm_weight_grad(
    normed_grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor, width: int
) -> torch.Tensor:
    """torch's fused RMSNorm weight gradient of the norm's output gradient over rows of ``width``, in the dtype Gemma's
    casting gives it: the input's where the weight shares it, else fp32 over upcast copies, then the weight's."""
    compute = x.dtype if weight.dtype == x.dtype else torch.float32
    rows = (-1, width)
    _, grad = torch.ops.aten._fused_rms_norm_backward(
        normed_grad.reshape(rows).to(compute),
        x.reshape(rows).to(compute),
        [width],
        rstd.reshape(-1, 1),
        weight.to(compute),
        [False, True],
    )
    return grad.to(weight.dtype)


def warm_rms_norm_weight_grad(device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, width: int) -> None:
    """Load every form of torch's weight-gradient kernel rows of ``width`` in ``dtype`` reach. Rank-local."""
    weight = torch.zeros(width, device=device, dtype=weight_dtype)
    for rows in _WARM_ROWS:
        x = torch.zeros(rows, width, device=device, dtype=dtype)
        rms_norm_weight_grad(x, x, torch.ones(rows, device=device), weight, width)
