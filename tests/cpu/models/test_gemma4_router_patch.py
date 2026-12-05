#!/usr/bin/env python
"""The Gemma 4 router patch reaches Gemma 4 alone, the knob leaves upstream's router alone, the replacement forward is
upstream's bit for bit with the per-expert scale's gather on torch's indexing or on the kernel's autograd node, the
gather takes that node only on a form the self-check admitted and on a plain tensor, and the warm-up admits exactly the
forms its self-check passes, at every compute dtype of each router's scale, and launches a binary per sort size class.
The router input kernel takes only a router on torch's fused weightless norm with a plain scale in the input's dtype,
off autocast, on aligned rows, and the warm-up checks each of its forms and sends a form that differs upstream. The
kernels' numerics are the GPU suite's."""

import logging
from types import SimpleNamespace

import pytest
import torch
import transformers
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4TextConfig

from halo.kernels import index_gather as ig
from halo.kernels.index_gather import index_gather, warm_index_gather
from halo.kernels.raw_bits import same_bits
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import gemma4
from halo.models.families.gemma4 import _ROUTER_PATCHED_ATTR, UPSTREAM_ROUTER_FORWARD, apply_gemma4_patches
from tests.common.triton_binaries import RecordingKernel

_ROUTER = gemma4_modeling.Gemma4TextRouter
_CPU = torch.device("cpu")
_BF16 = torch.bfloat16
_EXPERTS = 16
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)


@pytest.fixture(autouse=True)
def upstream_router(monkeypatch):
    """Each test starts from upstream's forward and no admitted form, whatever an earlier one in this process did."""
    monkeypatch.delenv("HALO_GEMMA4_ROUTER_KERNELS", raising=False)
    monkeypatch.setattr(_ROUTER, "forward", UPSTREAM_ROUTER_FORWARD)
    monkeypatch.setattr(ig, "_verified_forms", set())


def _patched() -> bool:
    return getattr(_ROUTER.forward, _ROUTER_PATCHED_ATTR, False)


@pytest.mark.parametrize(
    ("config", "reached"),
    [
        pytest.param(Gemma4TextConfig(), True, id="gemma4_text"),
        pytest.param(transformers.Gemma4Config(), True, id="gemma4"),
        pytest.param(transformers.Gemma3TextConfig(), False, id="gemma3_text"),
    ],
)
def test_the_family_patches_reach_gemma4_alone(config, reached):
    apply_family_patches(config, None)
    assert _patched() == reached


def test_applying_twice_wraps_once():
    apply_gemma4_patches()
    installed = _ROUTER.forward
    apply_gemma4_patches()
    assert _ROUTER.forward is installed


def test_the_knob_leaves_upstream_alone(monkeypatch):
    monkeypatch.setenv("HALO_GEMMA4_ROUTER_KERNELS", "0")
    apply_gemma4_patches()
    assert _ROUTER.forward is UPSTREAM_ROUTER_FORWARD


def test_a_moved_upstream_signature_fails_at_load(monkeypatch):
    def moved(self, hidden_states, router_mask=None):
        raise AssertionError("never called")

    monkeypatch.setattr(_ROUTER, "forward", moved)
    with pytest.raises(RuntimeError, match="re-derive it"):
        apply_gemma4_patches()


def _router(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    router = _ROUTER(Gemma4TextConfig(hidden_size=64, num_experts=_EXPERTS, top_k_experts=4))
    with torch.no_grad():
        router.scale.uniform_(0.5, 1.5)
        router.per_expert_scale.uniform_(0.5, 1.5)
    return router.to(dtype)


def _torch_index_backward(index, grad, entries):
    return torch.zeros(entries, dtype=grad.dtype).index_put_((index.reshape(-1),), grad.reshape(-1), accumulate=True)


def _outputs_and_grads(router, hidden):
    router.zero_grad(set_to_none=True)
    hidden = hidden.detach().requires_grad_()
    probabilities, weights, index = router(hidden)
    (weights * torch.linspace(-1, 1, weights.numel()).view_as(weights)).sum().backward()
    return [probabilities, weights, index, hidden.grad, *(p.grad for p in router.parameters())]


@pytest.mark.parametrize("admitted", [False, True], ids=["torch_indexing", "kernel_node"])
@pytest.mark.parametrize("dtype", [_BF16, torch.float32])
def test_the_replacement_forward_is_upstreams(monkeypatch, admitted, dtype):
    """With the form admitted, the kernel's node runs torch's own index-put in its place: the plumbing, not the bits."""
    router = _router(dtype)
    hidden = torch.randn(37, 64).to(dtype)
    want = _outputs_and_grads(router, hidden)
    apply_gemma4_patches()
    if admitted:
        ig._verified_forms.add((_CPU, dtype, _EXPERTS))
        monkeypatch.setattr(ig, "_index_backward", _torch_index_backward)
    got = _outputs_and_grads(router, hidden)
    assert all(same_bits(a, b) for a, b in zip(got, want, strict=True))


class _Subclass(torch.Tensor):
    pass


def test_only_an_admitted_plain_tensor_takes_the_kernels_node():
    index = torch.tensor([[0, 3], [3, 1]])
    source = torch.ones(_EXPERTS, requires_grad=True)
    assert index_gather(source, index).grad_fn.name() == "IndexBackward0"
    ig._verified_forms.add((_CPU, torch.float32, _EXPERTS))
    assert index_gather(source, index).grad_fn.name().endswith("_IndexGatherBackward")
    assert (
        index_gather(torch.nn.Parameter(torch.ones(_EXPERTS)), index).grad_fn.name().endswith("_IndexGatherBackward")
    )
    assert index_gather(source.detach().half().requires_grad_(), index).grad_fn.name() == "IndexBackward0"
    assert index_gather(torch.ones(_EXPERTS + 1, requires_grad=True), index).grad_fn.name() == "IndexBackward0"
    subclass = torch.ones(_EXPERTS).as_subclass(_Subclass).requires_grad_()
    assert "_IndexGather" not in index_gather(subclass, index).grad_fn.name()


def test_a_mismatch_keeps_torchs_backward_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(ig, "_kernel_mismatch", lambda *args: "torch.float32")
    with caplog.at_level(logging.WARNING, logger=ig.__name__):
        warm_index_gather(_CPU, _BF16, _EXPERTS)
    assert not ig._verified_forms
    assert "keeps torch's backward" in caplog.text


def test_the_warm_up_launches_a_binary_per_sort_size_class_and_admits(monkeypatch):
    monkeypatch.setattr(ig, "_kernel_mismatch", lambda *args: None)
    recorder = RecordingKernel(ig._index_backward_kernel)
    monkeypatch.setattr(ig, "_index_backward_kernel", recorder)
    counts = []
    sort = torch.sort
    monkeypatch.setattr(torch, "sort", lambda keys, stable: counts.append(keys.numel()) or sort(keys, stable=stable))
    warm_index_gather(_CPU, _BF16, _EXPERTS)
    assert ig._verified_forms == {(_CPU, _BF16, _EXPERTS)}
    assert counts == list(ig._WARM_COUNTS)
    assert recorder.binaries
    warmed = set(recorder.binaries)
    shifted = torch.zeros(101, dtype=_BF16)[1:]
    ig._index_backward(torch.arange(100) % _EXPERTS, shifted, _EXPERTS)
    assert recorder.binaries == warmed, "a gradient off 16-byte alignment selected another binary"


def _placed(router: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """``router`` with its scales reporting ``device``, which the warm-up reads and never touches."""
    for name in ("scale", "per_expert_scale"):
        scale = router._parameters.pop(name)
        router.__dict__[name] = SimpleNamespace(device=device, dtype=scale.dtype, numel=scale.numel)
    return router


def test_the_warm_up_reaches_every_compute_dtype_of_each_router(monkeypatch):
    """An fp32 scale computes in fp32, bf16 or fp16; a bf16 one in bf16; a router off CUDA is skipped."""
    warmed = []
    monkeypatch.setattr(gemma4, "warm_index_gather", lambda *form: warmed.append(form))
    cuda = torch.device("cuda", 0)
    model = torch.nn.ModuleList(
        [_placed(_router(torch.float32), cuda), _placed(_router(_BF16), cuda), _router(torch.float32)]
    )
    gemma4.warm_gemma4_router_kernels(model)
    assert sorted(warmed, key=str) == sorted(
        [(cuda, torch.float32, _EXPERTS), (cuda, _BF16, _EXPERTS), (cuda, torch.float16, _EXPERTS)], key=str
    )


def _native(router: torch.nn.Module) -> torch.nn.Module:
    apply_fused_modules_to_model(router, _LIGER_SPEC, {"rms_norm": True})
    return router


class _SubclassParameter(torch.nn.Parameter):
    pass


def test_the_router_input_kernel_takes_only_routers_it_matches():
    router = _native(_router(_BF16))
    hidden = torch.zeros(8, 64, dtype=_BF16)
    assert gemma4._router_input_refusal(router, hidden) is None
    assert "own arithmetic" in gemma4._router_input_refusal(_router(_BF16), hidden)
    with torch.autocast("cpu", dtype=_BF16):
        assert "autocast" in gemma4._router_input_refusal(router, hidden)
    assert "not the hidden states'" in gemma4._router_input_refusal(router, hidden.float())
    misaligned = torch.zeros(8 * 64 + 1, dtype=_BF16)[1:].view(8, 64)
    assert "misaligned" in gemma4._router_input_refusal(router, misaligned)
    subclass = _native(_router(_BF16))
    subclass.scale = _SubclassParameter(torch.ones(64, dtype=_BF16))
    assert "_SubclassParameter" in gemma4._router_input_refusal(subclass, hidden)
    setattr(router, gemma4._ROUTER_MISMATCH_ATTR, "the kernel differs")
    assert gemma4._router_input_refusal(router, hidden) == "the kernel differs"


def test_the_warm_up_checks_each_router_input_form_and_sends_a_mismatch_upstream(monkeypatch, caplog):
    """Each compute dtype of each native router's scale is compiled and probed once; a router off torch's fused norm
    is left out; every router reaching a form that differs is marked."""
    cuda = torch.device("cuda", 0)
    compiled, probed = [], []
    monkeypatch.setattr(gemma4, "warm_index_gather", lambda *form: None)
    monkeypatch.setattr(gemma4, "warm_router_input_norm_kernels", lambda *form: compiled.append(form))

    def mismatch(router, device, dtype):
        probed.append((device, dtype))
        return "output" if dtype == torch.float16 else None

    monkeypatch.setattr(gemma4, "_router_input_mismatch", mismatch)
    full, half, plain = (
        _placed(_native(_router(torch.float32)), cuda),
        _placed(_native(_router(torch.float16)), cuda),
        _placed(_router(torch.float32), cuda),
    )
    with caplog.at_level(logging.WARNING, logger=gemma4.__name__):
        gemma4.warm_gemma4_router_kernels(torch.nn.ModuleList([full, half, plain]))
    forms = {(cuda, dtype, 64) for dtype in (torch.float32, _BF16, torch.float16)}
    assert sorted(compiled, key=str) == sorted(forms, key=str)
    assert sorted(probed, key=str) == sorted(((d, t) for d, t, _ in forms), key=str)
    assert getattr(full, gemma4._ROUTER_MISMATCH_ATTR) == getattr(half, gemma4._ROUTER_MISMATCH_ATTR)
    assert "output differs from upstream's" in getattr(half, gemma4._ROUTER_MISMATCH_ATTR)
    assert not hasattr(plain, gemma4._ROUTER_MISMATCH_ATTR)
    assert "on the 2 routers of this form" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
