"""The fused head-norm rotary kernel against upstream Gemma 4's norms and rotary, for the interpreted CPU tests: the
dtype each output and gradient takes and its distance from upstream's. Run under ``TRITON_INTERPRET=1``."""

from collections.abc import Callable

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels.head_norm_rotary import key_value_rms_norm_rotary

HEAD_DIM = 128
EPS = 1e-6
# (projection, rotary tables): fp16 and fp32 alone, as the interpreter's bf16 store does not round as a GPU's does.
DTYPE_PAIRS = (
    (torch.float16, torch.float32),
    (torch.float32, torch.float16),
    (torch.float16, torch.float16),
    (torch.float32, torch.float32),
)
# Against upstream's own Gemma4RMSNorm, whose arithmetic differs from torch's fused norm that the kernel follows.
ERROR_MAX = 2e-3


def _upstream(x: torch.Tensor, k_norm, v_norm, cos: torch.Tensor, sin: torch.Tensor):
    heads = x.view(*x.shape[:-1], -1, HEAD_DIM)
    keys = gemma4_modeling.apply_rotary_pos_emb(k_norm(heads), cos, sin, unsqueeze_dim=2)
    return keys.transpose(1, 2), v_norm(heads).transpose(1, 2)


def _relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm()).item()


def compare(dtype: torch.dtype, table_dtype: torch.dtype, kernel: Callable = key_value_rms_norm_rotary) -> list[str]:
    """Keys and values off one projection: each output in upstream's dtype and within ``ERROR_MAX`` of it, and the
    backward's input gradient in the projection's dtype, finite."""
    generator = torch.Generator().manual_seed(0)
    x = (3 * torch.randn(2, 5, 2 * HEAD_DIM, generator=generator)).to(dtype).requires_grad_(True)
    k_norm = gemma4_modeling.Gemma4RMSNorm(HEAD_DIM)
    v_norm = gemma4_modeling.Gemma4RMSNorm(HEAD_DIM, with_scale=False)
    with torch.no_grad():
        k_norm.weight.copy_(1 + 0.3 * torch.randn(HEAD_DIM, generator=generator))
    # The weight gradient is torch's fused RMSNorm backward, which has no CPU kernel.
    k_norm.weight.requires_grad_(False)
    angles = torch.randn(2, 5, HEAD_DIM // 2, generator=generator)
    cos, sin = (torch.cat([table, table], dim=-1).to(table_dtype) for table in (angles.cos(), angles.sin()))
    keys, values = kernel(x, HEAD_DIM, EPS, k_norm.weight, cos, sin, EPS)
    with torch.no_grad():
        expected = _upstream(x, k_norm, v_norm, cos, sin)
    pair = f"{dtype} projection, {table_dtype} tables"
    findings = []
    for name, got, want in zip(("keys", "values"), (keys, values), expected, strict=True):
        if got.dtype != want.dtype:
            findings.append(f"{pair}: {name} in {got.dtype}, upstream's in {want.dtype}")
        elif _relative_error(got, want) > ERROR_MAX:
            findings.append(f"{pair}: {name} {_relative_error(got, want):.2e} from upstream's")
    (grad,) = torch.autograd.grad((keys.float().sum() + values.float().sum(),), (x,))
    if grad.dtype != dtype or not torch.isfinite(grad).all():
        findings.append(f"{pair}: input gradient in {grad.dtype}, finite {bool(torch.isfinite(grad).all())}")
    return findings


def output_findings() -> list[str]:
    return [finding for pair in DTYPE_PAIRS for finding in compare(*pair)]


def _unpromoted_keys(x: torch.Tensor, *args) -> tuple[torch.Tensor, torch.Tensor]:
    keys, values = key_value_rms_norm_rotary(x, *args)
    return keys.to(x.dtype), values


def control_findings() -> list[str]:
    """Empty when the comparison flags keys written in the projection's dtype under fp32 tables."""
    if compare(torch.float16, torch.float32, _unpromoted_keys):
        return []
    return ["keys rounded to the projection's dtype passed the comparison"]
