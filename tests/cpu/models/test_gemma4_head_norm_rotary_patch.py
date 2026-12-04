#!/usr/bin/env python
"""The Gemma 4 head-norm rotary patch reaches Gemma 4 alone, the knob leaves upstream's attention alone, a model off CUDA
runs upstream's own forward, and the replacement forward, over eager forms of the kernels, is upstream's bit for bit on
the sliding, global (keys as values), KV-shared and cached paths. The kernels' numerics are the GPU suite's."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4TextConfig

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import gemma4
from halo.models.families.gemma4 import _PATCHED_ATTR, UPSTREAM_ATTENTION_FORWARD, apply_gemma4_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_ATTENTION = gemma4_modeling.Gemma4TextAttention
_GENERATED_TOKENS = 4


@pytest.fixture(autouse=True)
def upstream_attention(monkeypatch):
    """Each test starts from upstream's forward, whatever an earlier one in this process installed."""
    monkeypatch.delenv("HALO_GEMMA4_HEAD_NORM_ROTARY", raising=False)
    monkeypatch.setattr(_ATTENTION, "forward", UPSTREAM_ATTENTION_FORWARD)


def _patched() -> bool:
    return getattr(_ATTENTION.forward, _PATCHED_ATTR, False)


@pytest.mark.parametrize(
    ("config", "reached"),
    [
        pytest.param(Gemma4TextConfig(), True, id="gemma4_text"),
        pytest.param(transformers.Gemma4Config(), True, id="gemma4"),
        pytest.param(transformers.Gemma3TextConfig(), False, id="gemma3_text"),
        pytest.param(transformers.Qwen3MoeConfig(), False, id="qwen3_moe"),
    ],
)
def test_the_family_patches_reach_gemma4_alone(config, reached):
    apply_family_patches(config, None)
    assert _patched() == reached


def test_applying_twice_wraps_once():
    apply_gemma4_patches()
    installed = _ATTENTION.forward
    apply_gemma4_patches()
    assert _ATTENTION.forward is installed


def test_the_knob_leaves_upstream_alone(monkeypatch):
    monkeypatch.setenv("HALO_GEMMA4_HEAD_NORM_ROTARY", "0")
    stock = _ATTENTION.forward
    apply_gemma4_patches()
    assert _ATTENTION.forward is stock


def test_a_moved_upstream_signature_fails_at_load(monkeypatch):
    def moved(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        raise AssertionError("never called")

    monkeypatch.setattr(_ATTENTION, "forward", moved)
    with pytest.raises(RuntimeError, match="re-derive it"):
        apply_gemma4_patches()


def test_an_input_on_cuda_takes_the_replacement(monkeypatch):
    """The dispatch alone, on stand-ins: the replacement runs on GPU in the kernel suite."""
    monkeypatch.setattr(_ATTENTION, "forward", lambda self, hidden_states, *args, **kwargs: "upstream")
    monkeypatch.setattr(gemma4, "_fused_attention_forward", lambda self, hidden_states, *args, **kwargs: "fused")
    monkeypatch.setattr(gemma4, "verify_upstream_parameters", lambda *args: None)
    apply_gemma4_patches()
    forward = _ATTENTION.forward
    assert forward(None, SimpleNamespace(is_cuda=False, dtype=torch.bfloat16)) == "upstream"
    assert forward(None, SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)) == "fused"
    assert forward(None, SimpleNamespace(is_cuda=True, dtype=torch.float32)) == "fused"
    assert forward(None, SimpleNamespace(is_cuda=True, dtype=torch.float64)) == "upstream"


def _eager_norm_rotary(heads, eps, weight=None, cos=None, sin=None):
    """Upstream's ops on a ``[B, S, H, D]`` view: its norm, its rotary, its transpose."""
    upcast = heads.float()
    normed = upcast * torch.pow(upcast.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        normed = normed * weight.float()
    normed = normed.type_as(heads)
    if cos is not None:
        normed = gemma4_modeling.apply_rotary_pos_emb(normed, cos, sin, unsqueeze_dim=2)
    return normed.transpose(1, 2)


def _eager_heads(x, head_dim, eps, weight=None, cos=None, sin=None):
    return _eager_norm_rotary(x.view(*x.shape[:-1], -1, head_dim), eps, weight, cos, sin)


def _eager_keys_and_values(x, head_dim, eps, weight, cos, sin, values_eps):
    # One view feeds both norms, as upstream's does: an fp32 run sums their gradients in the same order.
    heads = x.view(*x.shape[:-1], -1, head_dim)
    return _eager_norm_rotary(heads, eps, weight, cos, sin), _eager_norm_rotary(heads, values_eps)


def _unrotated_keys_and_values(x, head_dim, eps, weight, cos, sin, values_eps):
    heads = x.view(*x.shape[:-1], -1, head_dim)
    return _eager_norm_rotary(heads, eps, weight), _eager_norm_rotary(heads, values_eps)


def _trace(overrides: dict, dtype: torch.dtype) -> list[torch.Tensor]:
    """The loss, every gradient and hidden state of a training step, then a greedy cached generate."""
    torch.manual_seed(7)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=overrides).to(dtype).train()
    ids = torch.randint(0, model.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(5))
    out = model(input_ids=ids, labels=ids, output_hidden_states=True, use_cache=False)
    out.loss.backward()
    generated = model.eval().generate(input_ids=ids, max_new_tokens=_GENERATED_TOKENS, do_sample=False, use_cache=True)
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    return [out.loss.detach(), *grads, *out.hidden_states, generated]


def _identical(got: list[torch.Tensor], want: list[torch.Tensor]) -> bool:
    return len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def _replacement_on_eager_kernels(monkeypatch, keys_and_values=_eager_keys_and_values) -> None:
    monkeypatch.setattr(gemma4, "head_rms_norm_rotary", _eager_heads)
    monkeypatch.setattr(gemma4, "key_value_rms_norm_rotary", keys_and_values)
    monkeypatch.setattr(_ATTENTION, "forward", gemma4._fused_attention_forward)


# Sliding and global layers with keys as values, a layer with its own value projection, and KV-shared trailing layers.
_GEOMETRIES = {
    "keys_as_values": {"num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"]},
    "value_projection": {"attention_k_eq_v": False, "layer_types": ["sliding_attention", "full_attention"]},
    "kv_shared": {
        "num_hidden_layers": 4,
        "num_kv_shared_layers": 2,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    },
}


@pytest.mark.parametrize("geometry", sorted(_GEOMETRIES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_replacement_is_upstreams_line_for_line(monkeypatch, geometry, dtype):
    """What a transformers bump can move under an unchanged signature: a new norm, cast or branch in the body."""
    stock = _trace(_GEOMETRIES[geometry], dtype)
    _replacement_on_eager_kernels(monkeypatch)
    assert _identical(_trace(_GEOMETRIES[geometry], dtype), stock)


def test_the_line_for_line_check_sees_unrotated_keys(monkeypatch):
    stock = _trace(_GEOMETRIES["keys_as_values"], torch.float32)
    _replacement_on_eager_kernels(monkeypatch, keys_and_values=_unrotated_keys_and_values)
    assert not _identical(_trace(_GEOMETRIES["keys_as_values"], torch.float32), stock)


def test_a_model_off_cuda_runs_upstream(monkeypatch):
    """No kernel is reached, and every output and gradient is upstream's bit for bit."""

    def refused(*_args, **_kwargs):
        raise AssertionError("a kernel was reached off CUDA")

    stock = _trace(_GEOMETRIES["keys_as_values"], torch.float32)
    apply_gemma4_patches()
    assert _patched()
    with (
        patch.object(gemma4, "head_rms_norm_rotary", refused),
        patch.object(gemma4, "key_value_rms_norm_rotary", refused),
    ):
        assert _identical(_trace(_GEOMETRIES["keys_as_values"], torch.float32), stock)


@pytest.mark.parametrize("old_name", ["past_key_values", "cache_params"])
def test_a_legacy_cache_name_reaches_the_replacement_as_cache(monkeypatch, old_name):
    seen = {}

    def fused(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs):
        seen["cache"], seen["kwargs"] = cache, kwargs
        return "fused"

    monkeypatch.setattr(gemma4, "_fused_attention_forward", fused)
    apply_gemma4_patches()
    cache = object()
    hidden = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    assert _ATTENTION.forward(None, hidden, None, None, {}, **{old_name: cache}) == "fused"
    assert seen == {"cache": cache, "kwargs": {}}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
