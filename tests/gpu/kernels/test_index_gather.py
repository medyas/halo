#!/usr/bin/env python
"""The index-gather backward against torch's sorted index-put kernel, raw bits: at Gemma 4 26B-A4B's router shape (128
experts, top 8) at 1k, 4k and 16k tokens under uniform, skewed and single-expert routing, on adversarial gradients
(signed zeros, extreme and non-finite values), in bf16, fp16 and fp32, where no rounding hides a lane's order, and at
entry counts past a byte key; through the patched router against upstream's; a wrong kernel failing the self-check; and
no binary a step selects past the warm-up."""

from unittest.mock import patch

import numpy as np
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4TextConfig

from halo.kernels import index_gather as ig
from halo.kernels.index_gather import index_gather, warm_index_gather
from halo.kernels.raw_bits import same_bits
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, _router_forward
from tests.common.harness import gpu_test_main, record_check

_DEVICE = torch.device("cuda", torch.cuda.current_device())
_BF16 = torch.bfloat16
_EXPERTS = 128
_TOP_K = 8
_HIDDEN = 2816
_TOKENS = (1024, 4096, 16384)
_ROUTINGS = ("uniform", "skewed", "one_expert")
_KINDS = ("normal", "scaled", "signed_zeros", "extreme", "non_finite")


def _index(tokens: int, routing: str, entries: int = _EXPERTS, seed: int = 0) -> torch.Tensor:
    """``[tokens, top_k]`` distinct experts per token: uniform, Zipf-skewed (one expert in most rows, others with runs
    shorter than a warp), or one expert in every row."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, entries, device="cuda", generator=generator)
    if routing == "skewed":
        scores = scores / torch.arange(1, entries + 1, device="cuda") ** 1.5
    elif routing == "one_expert":
        scores[:, 3] = 2.0
    return scores.topk(_TOP_K, dim=-1).indices


def _grad(shape, kind: str, dtype: torch.dtype, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    grad = torch.randn(shape, device="cuda", generator=generator)
    if kind == "scaled":
        grad = grad * 10 ** (2 * torch.randn(shape, device="cuda", generator=generator))
    elif kind == "signed_zeros":
        grad = torch.where(torch.rand(shape, device="cuda", generator=generator) < 0.9, -0.0, grad)
    elif kind == "extreme":
        grad = grad * (1e4 if dtype == torch.float16 else 1e36)
    elif kind == "non_finite":
        grad[0, :2], grad[5, 1] = float("inf"), float("nan")
    return grad.to(dtype)


def _torch_backward(index: torch.Tensor, grad: torch.Tensor, entries: int) -> torch.Tensor:
    source = torch.zeros(entries, device="cuda", dtype=grad.dtype, requires_grad=True)
    (want,) = torch.autograd.grad(source[index], source, grad)
    return want


def _kernel_backward(index: torch.Tensor, grad: torch.Tensor, entries: int) -> torch.Tensor:
    source = torch.zeros(entries, device="cuda", dtype=grad.dtype, requires_grad=True)
    out = index_gather(source, index)
    assert out.grad_fn.name().endswith("_IndexGatherBackward"), out.grad_fn.name()
    (got,) = torch.autograd.grad(out, source, grad)
    return got


def _admit(entries, dtypes) -> None:
    for count in entries:
        for dtype in dtypes:
            warm_index_gather(_DEVICE, dtype, count)
            assert (_DEVICE, dtype, count) in ig._verified_forms, (dtype, count)


def test_bits_match_torch_at_the_routers_shapes():
    dtypes = (_BF16, torch.float16, torch.float32)
    _admit((_EXPERTS,), dtypes)
    for tokens in _TOKENS:
        for routing in _ROUTINGS:
            index = _index(tokens, routing)
            for kind in _KINDS:
                for dtype in dtypes:
                    grad = _grad(index.shape, kind, dtype)
                    got, want = _kernel_backward(index, grad, _EXPERTS), _torch_backward(index, grad, _EXPERTS)
                    assert same_bits(got, want), (tokens, routing, kind, dtype)


def test_entry_counts_past_a_byte_key_match_torch():
    """1,000 entries sort on 16-bit keys and 40,000 on 32-bit ones, with runs of every length and empty entries."""
    _admit((1000, 40000), (_BF16, torch.float32))
    for entries in (1000, 40000):
        index = ig._probe_index(entries, _DEVICE)[:, None]
        for dtype in (_BF16, torch.float32):
            grad = _grad(index.shape, "scaled", dtype)
            got, want = _kernel_backward(index, grad, entries), _torch_backward(index, grad, entries)
            assert same_bits(got, want), (entries, dtype)


def _sum_in_slot_order(index: torch.Tensor, grad: torch.Tensor, entries: int) -> torch.Tensor:
    """Each entry's gradient summed serially in slot order, one fp32 addition at a time: torch's total with the lanes
    and the tree taken out."""
    sums = np.zeros(entries, dtype=np.float32)
    for entry, value in zip(index.reshape(-1).tolist(), grad.reshape(-1).float().cpu().numpy(), strict=True):
        sums[entry] = np.float32(sums[entry] + value)
    return torch.from_numpy(sums).to(device="cuda", dtype=grad.dtype)


def test_fp32_sums_are_torchs_lanes_and_tree():
    """In fp32 a serial slot-order sum, the negative control, differs from torch on runs of about 64 where the kernel
    matches it: the bits check reads the lanes' order."""
    _admit((_EXPERTS,), (torch.float32,))
    index = _index(1024, "uniform")
    grad = _grad(index.shape, "scaled", torch.float32)
    want = _torch_backward(index, grad, _EXPERTS)
    assert same_bits(_kernel_backward(index, grad, _EXPERTS), want)
    serial = _sum_in_slot_order(index, grad, _EXPERTS)
    differing = (serial.view(torch.int32) != want.view(torch.int32)).sum().item()
    assert differing > _EXPERTS // 4, f"a serial sum differs on only {differing} entries: the probe reads no order"


def _router(dtype: torch.dtype) -> torch.nn.Module:
    config = Gemma4TextConfig(hidden_size=_HIDDEN, num_experts=_EXPERTS, top_k_experts=_TOP_K)
    torch.manual_seed(0)
    router = gemma4_modeling.Gemma4TextRouter(config)
    with torch.no_grad():
        router.proj.weight.normal_(0, _HIDDEN**-0.5)
        router.scale.uniform_(0.5, 1.5)
        router.per_expert_scale.uniform_(0.5, 1.5)
    return router.to(device="cuda", dtype=dtype)


def _router_grads(router, forward, hidden: torch.Tensor, weights_grad: torch.Tensor, autocast: bool) -> list:
    router.zero_grad(set_to_none=True)
    hidden = hidden.detach().requires_grad_()
    with torch.autocast("cuda", dtype=_BF16, enabled=autocast):
        probabilities, weights, index = forward(router, hidden)
    (weights * weights_grad + probabilities[..., :1]).sum().backward()
    return [probabilities, weights, index, hidden.grad, *(p.grad for p in router.parameters())]


def test_the_routers_outputs_and_gradients_are_upstreams():
    """A bf16 router, and an fp32 one under bf16 autocast (its scale gathered in fp32), give upstream's outputs and every
    gradient bit for bit at 4k tokens."""
    for dtype, autocast in ((_BF16, False), (torch.float32, True)):
        router = _router(dtype)
        _admit((_EXPERTS,), (dtype,))
        generator = torch.Generator(device="cuda").manual_seed(2)
        hidden = torch.randn(4096, _HIDDEN, device="cuda", generator=generator).to(dtype)
        weights_grad = torch.randn(4096, _TOP_K, device="cuda", generator=generator)
        got = _router_grads(router, _router_forward, hidden, weights_grad, autocast)
        want = _router_grads(router, UPSTREAM_ROUTER_FORWARD, hidden, weights_grad, autocast)
        for position, (a, b) in enumerate(zip(got, want, strict=True)):
            assert same_bits(a, b), (dtype, position)


def test_a_wrong_kernel_fails_the_self_check():
    """A backward that sums each entry in fp64 and rounds once passes no fp32 probe: the form keeps torch's backward."""
    entries = 96
    ig._verified_forms.discard((_DEVICE, _BF16, entries))

    def rounded_once(index, grad, count):
        exact = torch.zeros(count, device="cuda", dtype=torch.float64)
        return exact.index_add_(0, index.reshape(-1), grad.reshape(-1).double()).to(grad.dtype)

    with patch.object(ig, "_index_backward", rounded_once):
        assert ig._kernel_mismatch(_DEVICE, _BF16, entries) is not None
        warm_index_gather(_DEVICE, _BF16, entries)
    assert (_DEVICE, _BF16, entries) not in ig._verified_forms
    source = torch.zeros(entries, device="cuda", dtype=_BF16, requires_grad=True)
    assert index_gather(source, torch.zeros(4, dtype=torch.long, device="cuda")).grad_fn.name() == "IndexBackward0"
    warm_index_gather(_DEVICE, _BF16, entries)
    assert (_DEVICE, _BF16, entries) in ig._verified_forms


def _compiled_binaries() -> int:
    caches = ig._index_backward_kernel.device_caches.get(torch.cuda.current_device())
    return len(caches[0]) if caches else 0


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """Any token count, and a gradient whose base sits off 16-byte alignment, selects a binary the warm-up built."""
    ig._index_backward_kernel.device_caches.clear()
    ig._verified_forms.clear()
    _admit((_EXPERTS,), (_BF16, torch.float32))
    warm = _compiled_binaries()
    assert warm, warm
    for dtype in (_BF16, torch.float32):
        for tokens in (1, 3, 100, 1024, 4097, 16384):
            index = _index(tokens, "skewed")
            grad = _grad(index.shape, "normal", dtype)
            shifted = torch.empty(grad.numel() + 1, device="cuda", dtype=dtype)[1:].view_as(grad).copy_(grad)
            for g in (grad, shifted):
                got, want = _kernel_backward(index, g, _EXPERTS), _torch_backward(index, g, _EXPERTS)
                assert same_bits(got, want), (dtype, tokens)
    assert _compiled_binaries() == warm, "a step compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="index_gather", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "bits_match_torch_at_the_routers_shapes", test_bits_match_torch_at_the_routers_shapes)
    record_check(checks, "entry_counts_past_a_byte_key_match_torch", test_entry_counts_past_a_byte_key_match_torch)
    record_check(checks, "fp32_sums_are_torchs_lanes_and_tree", test_fp32_sums_are_torchs_lanes_and_tree)
    record_check(
        checks, "the_routers_outputs_and_gradients_are_upstreams", test_the_routers_outputs_and_gradients_are_upstreams
    )
    record_check(checks, "a_wrong_kernel_fails_the_self_check", test_a_wrong_kernel_fails_the_self_check)
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
