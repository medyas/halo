#!/usr/bin/env python
"""The Gemma 4 head-norm rotary patch reaches Gemma 4 alone, the knob leaves upstream's attention alone, a model off CUDA
or a norm the kernels cannot read runs upstream's own forward, the replacement forward, over eager forms of the kernels,
is upstream's bit for bit on the sliding, global (keys as values), KV-shared and cached paths, the warm-up plans
exactly the kernel forms those paths reach, and its self-check sends a layer whose kernel form differs from upstream's
to upstream's forward. The kernels' numerics are the GPU suite's."""

import copy
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from transformers import Gemma4TextConfig

from halo.kernels.head_norm_rotary import HeadNormLaunch
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import gemma4
from halo.models.families.gemma4 import _PATCHED_ATTR, UPSTREAM_ATTENTION_FORWARD, apply_gemma4_patches
from tests.common.distributed import fake_process_group_mesh
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_ATTENTION = gemma4_modeling.Gemma4TextAttention
_GENERATED_TOKENS = 4
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)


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


def _stand_in_dispatch(monkeypatch):
    """The installed forward over stand-ins that name the path taken: the replacement runs on GPU in the kernel suite."""
    monkeypatch.setattr(_ATTENTION, "forward", lambda self, hidden_states, *args, **kwargs: "upstream")
    monkeypatch.setattr(gemma4, "_fused_attention_forward", lambda self, hidden_states, *args, **kwargs: "fused")
    monkeypatch.setattr(gemma4, "verify_upstream_parameters", lambda *args: None)
    monkeypatch.setattr(gemma4, "_refusals_logged", set())
    apply_gemma4_patches()
    return _ATTENTION.forward


def _hidden(dtype: torch.dtype = torch.bfloat16, *, is_cuda: bool = True) -> SimpleNamespace:
    return SimpleNamespace(is_cuda=is_cuda, dtype=dtype, device=torch.device("cpu"))


def _model(overrides: dict, *, liger_norms: bool = True) -> nn.Module:
    """The tiny Gemma 4, its norms on Halo's Liger norm (torch's fused RMSNorm) as ``use_liger_kernel`` installs it."""
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=overrides)
    if liger_norms:
        apply_fused_modules_to_model(model, _LIGER_SPEC, {"rms_norm": True})
    return model


def _attentions(overrides: dict, *, liger_norms: bool = True) -> list[nn.Module]:
    return [
        module for module in _model(overrides, liger_norms=liger_norms).modules() if isinstance(module, _ATTENTION)
    ]


def test_an_input_on_cuda_takes_the_replacement(monkeypatch):
    forward = _stand_in_dispatch(monkeypatch)
    attention = _attentions(_GEOMETRIES["keys_as_values"])[0]
    assert forward(attention, _hidden(is_cuda=False)) == "upstream"
    assert forward(attention, _hidden()) == "fused"
    assert forward(attention, _hidden(torch.float32)) == "fused"
    assert forward(attention, _hidden(torch.float64)) == "upstream"


def _shard_norm_weight(attention: nn.Module, name: str, mesh) -> None:
    """``name``'s weight as FSDP2 leaves a norm that is its own unit outside its forward: a DTensor shard."""
    norm = getattr(attention, name)
    norm.weight = nn.Parameter(distribute_tensor(norm.weight.detach(), mesh, [Shard(0)], src_data_rank=None))


@pytest.mark.parametrize("name", ["q_norm", "k_norm"])
def test_a_sharded_norm_weight_runs_upstream_logged_once(monkeypatch, caplog, name):
    """Upstream's forward runs the norm's own, whose pre-forward all-gather the kernels would skip."""
    forward = _stand_in_dispatch(monkeypatch)
    attentions = _attentions(_GEOMETRIES["value_projection"])
    with fake_process_group_mesh(0, 2) as mesh:
        for attention in attentions:
            _shard_norm_weight(attention, name, mesh)
        with caplog.at_level(logging.WARNING, logger=gemma4.__name__):
            assert [forward(attention, _hidden()) for attention in attentions] == ["upstream"] * len(attentions)
    warnings = [record.getMessage() for record in caplog.records if record.name == gemma4.__name__]
    assert warnings == [
        f"Gemma4TextAttention runs upstream's forward where {name}.weight is a DTensor, not a plain Parameter, "
        "outside the norm's own forward"
    ]


@pytest.mark.parametrize(
    ("norm_unit", "norm_unsharded", "refused"),
    [
        pytest.param(False, False, False, id="layer_unit"),
        pytest.param(True, True, False, id="norm_unit_unsharded_with_its_layer"),
        pytest.param(True, False, True, id="norm_unit_left_sharded"),
    ],
)
def test_fsdp2_unsharded_weights_take_the_kernels(norm_unit, norm_unsharded, refused):
    """Real ``fully_shard`` under a bf16 policy: a layer unit's unsharded norms are plain Parameters the kernels read; a
    norm that is its own unit stays a DTensor until its own unshard, which a layer pre-hook gives a mixed-dtype split."""
    model = _model(_GEOMETRIES["value_projection"])
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    with fake_process_group_mesh(0, 2) as mesh:
        for layer in model.model.layers:
            if norm_unit:
                fully_shard(layer.self_attn.q_norm, mesh=mesh, mp_policy=policy)
            fully_shard(layer, mesh=mesh, mp_policy=policy)
        verdicts = []
        for layer in model.model.layers:
            layer.unshard()
            if norm_unsharded:
                layer.self_attn.q_norm.unshard()
            verdicts.append(gemma4._kernel_refusal(layer.self_attn, torch.device("cpu")))
    if refused:
        assert all(verdict is not None and verdict.startswith("q_norm.weight is a DTensor") for verdict in verdicts)
    else:
        assert verdicts == [None] * len(verdicts)


@pytest.mark.parametrize("geometry", ["keys_as_values", "kv_shared", "value_projection"])
def test_a_norm_off_torchs_fused_rms_norm_runs_upstream_logged_once(monkeypatch, caplog, geometry):
    """Upstream's own ``Gemma4RMSNorm`` (``use_liger_kernel`` off) rounds and sums otherwise than the kernels."""
    forward = _stand_in_dispatch(monkeypatch)
    attentions = _attentions(_GEOMETRIES[geometry], liger_norms=False)
    with caplog.at_level(logging.WARNING, logger=gemma4.__name__):
        assert [forward(attention, _hidden()) for attention in attentions] == ["upstream"] * len(attentions)
    warnings = [record.getMessage() for record in caplog.records if record.name == gemma4.__name__]
    assert warnings == [
        "Gemma4TextAttention runs upstream's forward where q_norm runs Gemma4RMSNorm's own arithmetic, not torch's "
        "fused RMSNorm in Gemma's casting (use_liger_kernel), which the kernels reproduce bit for bit"
    ]


def test_an_eager_values_norm_beside_keys_as_values_runs_upstream(monkeypatch):
    """The keys-as-values kernel also stands in for ``v_norm``, which the layer never names in a call of its own."""
    forward = _stand_in_dispatch(monkeypatch)
    attentions = _attentions(_GEOMETRIES["keys_as_values"])
    attention = next(a for a in attentions if a.v_proj is None and not a.is_kv_shared_layer)
    attention.v_norm = gemma4_modeling.Gemma4RMSNorm(attention.head_dim, with_scale=False)
    assert forward(attention, _hidden()) == "upstream"


def test_a_norm_weight_of_another_shape_runs_upstream(monkeypatch):
    forward = _stand_in_dispatch(monkeypatch)
    attention = _attentions(_GEOMETRIES["keys_as_values"])[0]
    attention.k_norm.weight = nn.Parameter(attention.k_norm.weight.detach()[: attention.head_dim // 2].clone())
    assert forward(attention, _hidden()) == "upstream"


def test_upstream_never_scales_values_and_a_scaled_one_runs_upstream(monkeypatch):
    """The keys-as-values kernel writes the values without a weight: upstream builds ``v_norm`` with none, and a
    scaled one leaves the kernels."""
    forward = _stand_in_dispatch(monkeypatch)
    attentions = [
        attention
        for geometry in _GEOMETRIES.values()
        for attention in _attentions(geometry)
        if not attention.is_kv_shared_layer
    ]
    assert attentions and not any(attention.v_norm.with_scale for attention in attentions)
    shared = next(attention for attention in attentions if attention.v_proj is None)
    shared.v_norm = gemma4_modeling.Gemma4RMSNorm(shared.head_dim, with_scale=True)
    assert forward(shared, _hidden()) == "upstream"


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


def _recorded_launches(model: nn.Module, autocast_dtype: torch.dtype | None = None) -> set[HeadNormLaunch]:
    """The kernel forms one forward and backward of ``model`` reach through the replacement, on eager kernels."""
    seen = set()

    def heads(x, head_dim, eps, weight=None, cos=None, sin=None):
        seen.add(HeadNormLaunch(x.dtype, _dtype(weight), _dtype(cos), head_dim, False))
        return _eager_heads(x, head_dim, eps, weight, cos, sin)

    def keys_and_values(x, head_dim, eps, weight, cos, sin, values_eps):
        seen.add(HeadNormLaunch(x.dtype, _dtype(weight), _dtype(cos), head_dim, True))
        return _eager_keys_and_values(x, head_dim, eps, weight, cos, sin, values_eps)

    ids = torch.randint(0, model.config.vocab_size, (1, 8), generator=torch.Generator().manual_seed(5))
    with (
        patch.object(gemma4, "head_rms_norm_rotary", heads),
        patch.object(gemma4, "key_value_rms_norm_rotary", keys_and_values),
        patch.object(_ATTENTION, "forward", gemma4._fused_attention_forward),
        torch.autocast("cpu", dtype=autocast_dtype or torch.bfloat16, enabled=autocast_dtype is not None),
    ):
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    return seen


def _dtype(tensor: torch.Tensor | None) -> torch.dtype | None:
    return None if tensor is None else tensor.dtype


def _planned_launches(model: nn.Module) -> set[HeadNormLaunch]:
    return {
        launch
        for module in model.modules()
        if isinstance(module, _ATTENTION)
        for _name, launch in gemma4._named_kernel_launches(module)
    }


def _scale_q_norm_off(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, _ATTENTION):
            module.q_norm = gemma4_modeling.Gemma4RMSNorm(module.head_dim, with_scale=False)


def _scale_separate_v_norm(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, _ATTENTION) and not module.is_kv_shared_layer and module.v_proj is not None:
            module.v_norm = gemma4_modeling.Gemma4RMSNorm(module.head_dim)


def _fp32_norms(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if name.endswith(("q_norm", "k_norm")):
            module.float()


# (geometry, stored dtype, module edit): upstream's layouts, a scaled separate v_norm, an unscaled q_norm, and fp32
# norms beside bf16 projections, as a save keeps them.
_LAUNCH_CASES = {
    "keys_as_values_fp32": ("keys_as_values", torch.float32, None),
    "value_projection_fp32": ("value_projection", torch.float32, None),
    "kv_shared_bf16": ("kv_shared", torch.bfloat16, None),
    "scaled_values_fp32": ("value_projection", torch.float32, _scale_separate_v_norm),
    "unscaled_queries_bf16": ("keys_as_values", torch.bfloat16, _scale_q_norm_off),
    "fp32_norms_bf16": ("value_projection", torch.bfloat16, _fp32_norms),
}


@pytest.mark.parametrize("case", sorted(_LAUNCH_CASES))
def test_the_warm_up_plans_exactly_the_launches_a_step_reaches(case):
    """Every compute dtype the stored one admits: as stored, under autocast (weights and tables left stored), and cast
    whole as a mixed-precision policy casts it."""
    geometry, stored, edit = _LAUNCH_CASES[case]
    torch.manual_seed(7)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=_GEOMETRIES[geometry]).to(stored).train()
    if edit is not None:
        edit(model)
    reached = set()
    for dtype in gemma4._compute_dtypes(stored):
        reached |= _recorded_launches(model, autocast_dtype=None if dtype == stored else dtype)
        reached |= _recorded_launches(copy.deepcopy(model).to(dtype))
    assert _planned_launches(model) == reached


def test_the_launch_check_sees_a_missed_compute_dtype(monkeypatch):
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=_GEOMETRIES["keys_as_values"]).train()
    reached = _recorded_launches(model, autocast_dtype=torch.float16)
    monkeypatch.setattr(gemma4, "_compute_dtypes", lambda stored: (stored, torch.bfloat16))
    assert not reached <= _planned_launches(model)


def _torch_fused_norm_rotary(heads, eps, weight=None, cos=None, sin=None):
    """The kernels' contract on CPU, over a ``[B, S, H, D]`` view: torch's ``F.rms_norm`` in Gemma's casting,
    upstream's rotary, the transpose."""
    shape = heads.shape[-1:]
    if weight is not None and weight.dtype != heads.dtype:
        normed = torch.nn.functional.rms_norm(heads.float(), shape, weight.float(), eps).type_as(heads)
    else:
        normed = torch.nn.functional.rms_norm(heads, shape, weight, eps)
    if cos is not None:
        normed = gemma4_modeling.apply_rotary_pos_emb(normed, cos, sin, unsqueeze_dim=2)
    return normed.transpose(1, 2)


def _torch_fused_heads(x, head_dim, eps, weight=None, cos=None, sin=None):
    return _torch_fused_norm_rotary(x.view(*x.shape[:-1], -1, head_dim), eps, weight, cos, sin)


def _torch_fused_keys_and_values(x, head_dim, eps, weight, cos, sin, values_eps):
    # One view feeds both norms, as upstream's does: an fp32 run sums their gradients in the same order.
    heads = x.view(*x.shape[:-1], -1, head_dim)
    return _torch_fused_norm_rotary(heads, eps, weight, cos, sin), _torch_fused_norm_rotary(heads, values_eps)


def _probe_cases() -> list[tuple[nn.Module, str, HeadNormLaunch]]:
    """Every kernel form of every geometry, each with a layer and norm reaching it, fp32 storage so every compute
    dtype shows."""
    cases = {}
    for geometry in sorted(_GEOMETRIES):
        for attention in _attentions(_GEOMETRIES[geometry]):
            for name, launch in gemma4._named_kernel_launches(attention):
                cases.setdefault(launch, (attention, name, launch))
    return list(cases.values())


def test_the_self_check_passes_the_kernels_contract(monkeypatch):
    """Kernels computing exactly upstream's chain pass on every form: no false alarm sends a layer to upstream."""
    monkeypatch.setattr(gemma4, "head_rms_norm_rotary", _torch_fused_heads)
    monkeypatch.setattr(gemma4, "key_value_rms_norm_rotary", _torch_fused_keys_and_values)
    cases = _probe_cases()
    assert {launch.emit_values for _, _, launch in cases} == {False, True}
    assert {launch.weight_dtype for _, _, launch in cases} >= {None, torch.float32, torch.bfloat16}
    for attention, name, launch in cases:
        assert gemma4._kernel_mismatch(attention, name, torch.device("cpu"), launch) is None, launch


def _gradient_scaled(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s values, with the gradient flowing back to it scaled by ``1 + 2**-6``."""
    return tensor + (tensor - tensor.detach()) * 2**-6


_PERTURBED_HEADS = {
    "output": lambda x, head_dim, eps, weight=None, cos=None, sin=None: (
        _torch_fused_heads(x, head_dim, eps, weight, cos, sin) * 2
    ),
    "input gradient": lambda x, head_dim, eps, weight=None, cos=None, sin=None: _torch_fused_heads(
        _gradient_scaled(x), head_dim, eps, weight, cos, sin
    ),
    "weight gradient": lambda x, head_dim, eps, weight=None, cos=None, sin=None: _torch_fused_heads(
        x, head_dim, eps, _gradient_scaled(weight), cos, sin
    ),
}


@pytest.mark.parametrize("stage", sorted(_PERTURBED_HEADS))
def test_the_self_check_names_the_stage_that_differs(monkeypatch, stage):
    monkeypatch.setattr(gemma4, "head_rms_norm_rotary", _PERTURBED_HEADS[stage])
    attention, name, launch = next(
        case for case in _probe_cases() if not case[2].emit_values and case[2].weight_dtype == torch.float32
    )
    assert gemma4._kernel_mismatch(attention, name, torch.device("cpu"), launch) == stage


def _reached(attentions: list[nn.Module]) -> dict:
    """What the warm-up probes: each kernel form, to the layers reaching it and the norm each reaches it through."""
    reached = {}
    for attention in attentions:
        for name, launch in gemma4._named_kernel_launches(attention):
            reached.setdefault((torch.device("cpu"), launch), {}).setdefault(attention, name)
    return reached


def test_a_mismatched_form_sends_its_layers_to_upstream_with_a_warning(monkeypatch, caplog):
    """A form a GPU computes off upstream's bits (keys as values here, the global layers') sends every layer reaching
    it to upstream's forward, warned at the check and once at the forward; the other layers keep the kernels."""
    probed = []

    def mismatch(attention, name, device, launch):
        probed.append(launch)
        return "weight gradient" if launch.emit_values else None

    monkeypatch.setattr(gemma4, "_kernel_mismatch", mismatch)
    attentions = _attentions(_GEOMETRIES["keys_as_values"])
    reached = _reached(attentions)
    with caplog.at_level(logging.WARNING, logger=gemma4.__name__):
        gemma4._route_mismatches_upstream(reached)
        assert sorted(probed, key=str) == sorted((launch for _, launch in reached), key=str), "each form once"
        forward = _stand_in_dispatch(monkeypatch)
        routes = [forward(attention, _hidden()) for attention in attentions]
        forward(attentions[1], _hidden())
    assert routes == ["upstream" if attention.v_proj is None else "fused" for attention in attentions]
    assert "upstream" in routes and "fused" in routes
    warnings = [record.getMessage() for record in caplog.records if record.name == gemma4.__name__]
    emitting = {launch for _, launch in reached if launch.emit_values}
    assert len(warnings) == len(emitting) + 1, warnings
    assert all("weight gradient differs from upstream's" in warning for warning in warnings), warnings


def test_a_layers_verdict_is_derived_once_until_a_norm_or_the_check_changes_it(monkeypatch):
    """A step reads the layer's standing verdict; swapping a norm module derives it again, and the self-check's mark
    reaches a layer that already ran."""
    forward = _stand_in_dispatch(monkeypatch)
    derived = []
    arithmetic_refusal = gemma4._arithmetic_refusal
    monkeypatch.setattr(
        gemma4, "_arithmetic_refusal", lambda attention: derived.append(attention) or arithmetic_refusal(attention)
    )
    attentions = _attentions(_GEOMETRIES["keys_as_values"])
    attention = next(a for a in attentions if a.v_proj is None and not a.is_kv_shared_layer)
    assert [forward(attention, _hidden()) for _ in range(3)] == ["fused"] * 3
    assert len(derived) == 1
    attention.v_norm = gemma4_modeling.Gemma4RMSNorm(attention.head_dim, with_scale=False)
    assert [forward(attention, _hidden()) for _ in range(2)] == ["upstream"] * 2
    assert len(derived) == 2
    other = next(a for a in attentions if a is not attention and not a.is_kv_shared_layer)
    assert forward(other, _hidden()) == "fused"
    monkeypatch.setattr(gemma4, "_kernel_mismatch", lambda *args: "weight gradient")
    gemma4._route_mismatches_upstream(_reached([other]))
    assert forward(other, _hidden()) == "upstream"


def test_layers_off_torchs_fused_norm_are_not_probed(monkeypatch):
    """Upstream's own norm already sends such a layer to upstream's forward, and its arithmetic is not the kernels'."""

    def mismatch(*_args):
        raise AssertionError("a layer off torch's fused RMSNorm was probed")

    monkeypatch.setattr(gemma4, "_kernel_mismatch", mismatch)
    attentions = _attentions(_GEOMETRIES["keys_as_values"], liger_norms=False)
    gemma4._route_mismatches_upstream(_reached(attentions))
    assert not any(hasattr(attention, gemma4._MISMATCH_ATTR) for attention in attentions)


@pytest.mark.parametrize("old_name", ["past_key_values", "cache_params"])
def test_a_legacy_cache_name_reaches_the_replacement_as_cache(monkeypatch, old_name):
    seen = {}

    def fused(self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs):
        seen["cache"], seen["kwargs"] = cache, kwargs
        return "fused"

    monkeypatch.setattr(gemma4, "_fused_attention_forward", fused)
    apply_gemma4_patches()
    cache = object()
    attention = _attentions(_GEOMETRIES["keys_as_values"])[0]
    assert _ATTENTION.forward(attention, _hidden(), None, None, {}, **{old_name: cache}) == "fused"
    assert seen == {"cache": cache, "kwargs": {}}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
