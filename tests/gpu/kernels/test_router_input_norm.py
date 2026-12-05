#!/usr/bin/env python
"""The router input kernel against upstream's Gemma 4 router ops on torch's fused weightless RMSNorm, raw bits: output,
input gradient and scale gradient at the 26B-A4B router's width at 1k, 4k and 16k tokens and on adversarial rows
(signed zeros, rows of zero gradient or zero input, squares past fp32), in bf16, fp16 and fp32; the whole patched
router against upstream's; a wrong kernel failing the self-check and sending its routers upstream; and no binary a step
selects past the warm-up."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4TextConfig

from halo.kernels import sandwich_norms
from halo.kernels.raw_bits import same_bits
from halo.kernels.sandwich_norms import router_input_norm, warm_router_input_norm_kernels
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families import gemma4
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, _router_forward, warm_gemma4_router_kernels
from tests.common.harness import gpu_test_main, record_check

_DEVICE = torch.device("cuda", torch.cuda.current_device())
_BF16 = torch.bfloat16
_WIDTH = 2816
_EPS = 1e-6
_SCALAR = _WIDTH**-0.5
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)
_KINDS = ("normal", "scaled", "signed_zeros", "zero_rows", "extreme")


def _inputs(rows: int, kind: str, dtype: torch.dtype, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    x, grad = randn(rows, _WIDTH), randn(rows, _WIDTH)
    if kind == "scaled":
        x = x * 10 ** (1.5 * randn(rows, 1))
        grad = grad * 10 ** (1.5 * randn(rows, 1))
    elif kind == "signed_zeros":
        grad = torch.where(torch.rand(rows, _WIDTH, device="cuda", generator=generator) < 0.95, -0.0, grad)
    elif kind == "zero_rows":
        grad[::3], grad[1::3], x[2::5] = -0.0, 0.0, 0.0
    elif kind == "extreme" and torch.finfo(dtype).max > 1e30:
        x[::2] *= 1e30
        grad[::3] = -0.0
    scale = (2 * torch.rand(_WIDTH, device="cuda", generator=generator) - 0.5).to(dtype)
    return x.to(dtype), scale, grad.to(dtype)


def _upstream(x, scale, scalar, eps):
    return F.rms_norm(x, (x.shape[-1],), None, eps) * scale * scalar


def _run(function, x, scale, grad, scale_grad: bool = True) -> list[torch.Tensor]:
    x = x.detach().requires_grad_()
    scale = scale.detach().requires_grad_(scale_grad)
    out = function(x, scale, _SCALAR, _EPS)
    inputs = (x, scale) if scale_grad else (x,)
    return [out.detach(), *torch.autograd.grad(out, inputs, grad)]


def _assert_exact(x, scale, grad, label: str, scale_grad: bool = True) -> None:
    got = _run(router_input_norm, x, scale, grad, scale_grad)
    want = _run(_upstream, x, scale, grad, scale_grad)
    for stage, a, b in zip(("output", "input gradient", "scale gradient"), got, want, strict=False):
        assert same_bits(a, b), f"{label}: {stage}: raw bits differ, {int((a != b).sum())} elements by value"


def test_bits_match_upstream_at_the_routers_shapes():
    for dtype in (_BF16, torch.float16, torch.float32):
        warm_router_input_norm_kernels(_DEVICE, dtype, _WIDTH)
        for rows in (1, 37, 1024, 4096, 16384):
            for kind in _KINDS:
                _assert_exact(*_inputs(rows, kind, dtype), f"{dtype} {rows} {kind}")
    _assert_exact(*_inputs(4096, "zero_rows", _BF16), "frozen scale", scale_grad=False)


def test_a_negated_zero_is_torchs():
    """A row of zero gradient gives torch's signed zeros in the input gradient, which value equality cannot see: the
    kernel's subtrahend is negated by a multiply, not Triton's unary minus."""
    x, scale, grad = _inputs(64, "normal", _BF16)
    grad[::2] = -0.0
    got = _run(router_input_norm, x, scale, grad)[1]
    want = _run(_upstream, x, scale, grad)[1]
    assert same_bits(got, want)
    assert torch.signbit(want[::2]).any() and not want[::2].any(), "the probe's zero-gradient rows hold no -0.0"


def _router(dtype: torch.dtype, liger: bool = True) -> torch.nn.Module:
    config = Gemma4TextConfig(hidden_size=_WIDTH, num_experts=128, top_k_experts=8)
    torch.manual_seed(0)
    router = gemma4_modeling.Gemma4TextRouter(config)
    with torch.no_grad():
        router.proj.weight.normal_(0, _WIDTH**-0.5)
        router.scale.uniform_(0.5, 1.5)
        router.per_expert_scale.uniform_(0.5, 1.5)
    if liger:
        apply_fused_modules_to_model(router, _LIGER_SPEC, {"rms_norm": True})
    return router.to(device="cuda", dtype=dtype)


def _router_grads(router, forward, hidden, weights_grad) -> list[torch.Tensor]:
    router.zero_grad(set_to_none=True)
    hidden = hidden.detach().requires_grad_()
    probabilities, weights, index = forward(router, hidden)
    (weights * weights_grad + probabilities[..., :1]).sum().backward()
    return [probabilities, weights, index, hidden.grad, *(p.grad for p in router.parameters())]


def test_the_patched_router_is_upstreams():
    """On Halo's Liger norm the patched router takes the kernel and gives upstream's outputs and every gradient."""
    router = _router(_BF16)
    warm_gemma4_router_kernels(router)
    generator = torch.Generator(device="cuda").manual_seed(2)
    hidden = torch.randn(4096, _WIDTH, device="cuda", generator=generator).to(_BF16)
    hidden[7] = 0.0
    weights_grad = torch.randn(4096, 8, device="cuda", generator=generator)
    assert gemma4._router_input_refusal(router, hidden) is None
    with patch.object(gemma4, "router_input_norm", wraps=router_input_norm) as kernel:
        got = _router_grads(router, _router_forward, hidden, weights_grad)
    assert kernel.called, "the patched router did not take the kernel"
    want = _router_grads(router, UPSTREAM_ROUTER_FORWARD, hidden, weights_grad)
    for position, (a, b) in enumerate(zip(got, want, strict=True)):
        assert same_bits(a, b), position


def _rounded_once(x, scale, scalar, eps):
    return (F.rms_norm(x.float(), (x.shape[-1],), None, eps) * scale.float() * scalar).to(x.dtype)


def test_a_wrong_kernel_fails_the_self_check():
    """A kernel that rounds once at the end differs from upstream's three roundings: the self-check sends the routers
    of its form to upstream's norm and scale."""
    router = _router(_BF16)
    with patch.object(gemma4, "router_input_norm", _rounded_once):
        assert gemma4._router_input_mismatch(router, _DEVICE, _BF16) == "output"
        warm_gemma4_router_kernels(router)
    hidden = torch.randn(64, _WIDTH, device="cuda", dtype=_BF16)
    assert "differs from upstream" in gemma4._router_input_refusal(router, hidden)
    fresh = _router(_BF16)
    warm_gemma4_router_kernels(fresh)
    assert gemma4._router_input_refusal(fresh, hidden) is None


def _compiled_binaries() -> int:
    total = 0
    for kernel in (sandwich_norms._router_input_forward_kernel, sandwich_norms._router_input_backward_kernel):
        caches = kernel.device_caches.get(torch.cuda.current_device())
        total += len(caches[0]) if caches else 0
    return total


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """Any row count, a gradient off 16-byte alignment and a frozen scale select binaries the warm-up built."""
    sandwich_norms._router_input_forward_kernel.device_caches.clear()
    sandwich_norms._router_input_backward_kernel.device_caches.clear()
    warm_router_input_norm_kernels(_DEVICE, _BF16, _WIDTH)
    warm = _compiled_binaries()
    assert warm, warm
    for rows in (1, 3, 100, 1024, 4097):
        x, scale, grad = _inputs(rows, "normal", _BF16)
        shifted = torch.empty(grad.numel() + 1, device="cuda", dtype=_BF16)[1:].view_as(grad).copy_(grad)
        for g in (grad, shifted):
            _assert_exact(x, scale, g, f"{rows}")
        _assert_exact(x, scale, grad, f"{rows} frozen", scale_grad=False)
    assert _compiled_binaries() == warm, "a step compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="router_input_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bits_match_upstream_at_the_routers_shapes", test_bits_match_upstream_at_the_routers_shapes)
    record_check(checks, "a_negated_zero_is_torchs", test_a_negated_zero_is_torchs)
    record_check(checks, "the_patched_router_is_upstreams", test_the_patched_router_is_upstreams)
    record_check(checks, "a_wrong_kernel_fails_the_self_check", test_a_wrong_kernel_fails_the_self_check)
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
