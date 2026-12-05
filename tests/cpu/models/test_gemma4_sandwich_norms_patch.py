#!/usr/bin/env python
"""The Gemma 4 sandwich-norm patch reaches Gemma 4's decoder layer alone, the knob leaves upstream's, an input off CUDA
or a layer the kernels cannot serve runs upstream's forward, the replacement forward is upstream's bit for bit with the
kernels' recipe in eager form (the residual's gradient summed in upstream's autograd order, which a wrong association
breaks), its misaligned-input path is upstream's, and the self-check names the stage that differs and sends that form's
layers upstream. Both sides run one autograd node per norm, as torch's fused CUDA norm does; the numerics are the GPU
suite's."""

import logging
from unittest.mock import patch

import pytest
import torch
import transformers
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn
from transformers import Gemma4TextConfig

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import gemma4
from halo.models.families.gemma4 import _SANDWICH_PATCHED_ATTR, UPSTREAM_DECODER_FORWARD, apply_gemma4_patches

_DECODER = gemma4_modeling.Gemma4TextDecoderLayer
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)
_HIDDEN = 64
_TOKENS = 12


@pytest.fixture(autouse=True)
def upstream_decoder(monkeypatch):
    """Each test starts from upstream's forward, whatever an earlier one in this process installed."""
    monkeypatch.delenv("HALO_GEMMA4_SANDWICH_NORMS", raising=False)
    monkeypatch.setattr(_DECODER, "forward", UPSTREAM_DECODER_FORWARD)


def _patched() -> bool:
    return getattr(_DECODER.forward, _SANDWICH_PATCHED_ATTR, False)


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
    installed = _DECODER.forward
    apply_gemma4_patches()
    assert _DECODER.forward is installed


def test_the_knob_leaves_upstream_alone(monkeypatch):
    monkeypatch.setenv("HALO_GEMMA4_SANDWICH_NORMS", "0")
    apply_gemma4_patches()
    assert _DECODER.forward is UPSTREAM_DECODER_FORWARD


def test_a_moved_upstream_signature_fails_at_load(monkeypatch):
    def moved(self, hidden_states, shared_kv_states=None, position_embeddings=None, **kwargs):
        raise AssertionError("never called")

    monkeypatch.setattr(_DECODER, "forward", moved)
    with pytest.raises(RuntimeError, match="re-derive it"):
        apply_gemma4_patches()


def _config(**overrides) -> Gemma4TextConfig:
    config = Gemma4TextConfig(
        **{
            "hidden_size": _HIDDEN,
            "intermediate_size": 32,
            "moe_intermediate_size": 16,
            "num_experts": 4,
            "top_k_experts": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "global_head_dim": 64,
            "num_hidden_layers": 1,
            "enable_moe_block": True,
            "layer_types": ["full_attention"],
            "vocab_size": 128,
            "hidden_size_per_layer_input": 0,
            **overrides,
        }
    )
    config._attn_implementation = "eager"
    return config


def _layer(*, liger_norms: bool = True, seed: int = 0, **overrides) -> nn.Module:
    torch.manual_seed(seed)
    layer = _DECODER(_config(**overrides), 0)
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if parameter.dim() > 1:
                parameter.normal_(0, 0.3)
            else:
                parameter.uniform_(0.5, 1.5)
        layer.layer_scalar.fill_(0.7)
    layer = layer.to(torch.bfloat16)
    if liger_norms:
        apply_fused_modules_to_model(layer, _LIGER_SPEC, {"rms_norm": True})
    return layer


def test_a_moe_layer_on_torchs_fused_norm_takes_the_kernels():
    assert gemma4._sandwich_refusal(_layer(), torch.zeros(1, dtype=torch.bfloat16)) is None


class _Shard(nn.Parameter):
    """A stand-in for the DTensor shard FSDP2 leaves outside its unit's forward."""


@pytest.mark.parametrize(
    ("change", "match"),
    [
        pytest.param(lambda layer: None, "own arithmetic", id="upstream_norms"),
        pytest.param({"enable_moe_block": False}, "dense or takes per-layer inputs", id="dense"),
        pytest.param({"hidden_size_per_layer_input": 8}, "dense or takes per-layer inputs", id="per_layer_input"),
        pytest.param(
            lambda layer: setattr(layer.post_feedforward_layernorm, "weight", _Shard(torch.ones(_HIDDEN))),
            "not a plain Parameter",
            id="sharded_weight",
        ),
        pytest.param(lambda layer: layer.pre_feedforward_layernorm_2.float(), "float32", id="weight_dtype"),
        pytest.param(lambda layer: setattr(layer, gemma4._SANDWICH_MISMATCH_ATTR, "probe"), "probe", id="mismatch"),
    ],
)
def test_a_layer_the_kernels_cannot_serve_is_refused(change, match):
    if isinstance(change, dict):
        layer = _layer(**change)
    else:
        layer = _layer(liger_norms=match != "own arithmetic")
        change(layer)
    refusal = gemma4._sandwich_refusal(layer, torch.zeros(1, dtype=torch.bfloat16))
    assert refusal is not None and match in refusal, refusal


def test_a_layers_verdict_is_derived_once_until_a_norm_changes_it(monkeypatch):
    """A step reads the layer's standing verdict and checks only what FSDP2 or the input changes per call: a swapped
    norm module derives it again."""
    derived = []
    arithmetic_refusal = gemma4._sandwich_arithmetic_refusal
    monkeypatch.setattr(
        gemma4, "_sandwich_arithmetic_refusal", lambda layer: derived.append(layer) or arithmetic_refusal(layer)
    )
    layer = _layer()
    hidden = torch.zeros(1, dtype=torch.bfloat16)
    assert [gemma4._sandwich_refusal(layer, hidden) for _ in range(3)] == [None] * 3
    assert len(derived) == 1
    assert "float32" in gemma4._sandwich_refusal(layer, hidden.float())
    layer.post_feedforward_layernorm = _layer(liger_norms=False).post_feedforward_layernorm
    assert "own arithmetic" in gemma4._sandwich_refusal(layer, hidden)
    assert len(derived) == 2


def test_autocast_is_refused():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        refusal = gemma4._sandwich_refusal(_layer(), torch.zeros(1, dtype=torch.bfloat16))
    assert refusal is not None and "autocast" in refusal


def test_an_input_on_cuda_takes_the_replacement(monkeypatch):
    monkeypatch.setattr(_DECODER, "forward", lambda self, hidden_states, *args, **kwargs: "upstream")
    monkeypatch.setattr(gemma4, "_sandwich_decoder_forward", lambda self, hidden_states, *a, **k: "fused")
    monkeypatch.setattr(gemma4, "verify_upstream_parameters", lambda *args: None)
    monkeypatch.setattr(gemma4, "_refusals_logged", set())
    apply_gemma4_patches()
    layer = _layer()

    class _Hidden:
        is_cuda, dtype, device = True, torch.bfloat16, torch.device("cpu")

    hidden = _Hidden()
    with patch.object(torch, "is_autocast_enabled", lambda *args: False):
        assert _DECODER.forward(layer, hidden) == "fused"
        hidden.dtype = torch.float64
        assert _DECODER.forward(layer, hidden) == "upstream"
    assert _DECODER.forward(layer, torch.zeros(1, 2, _HIDDEN, dtype=torch.bfloat16)) == "upstream"


# --- One autograd node per norm on both sides, and the kernels' recipe in eager form over the same arithmetic. ---


def _norm_rows(x, weight, eps):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    normed = rstd * xf
    return (normed if weight is None else weight.float() * normed).to(x.dtype), rstd


def _norm_grads(grad, x, weight, rstd):
    xf, gf = x.float(), grad.float()
    wf = torch.ones_like(xf[..., 0:1]) if weight is None else weight.float()
    stats = (gf * wf * xf * rstd).sum(-1, keepdim=True)
    dx = ((x.shape[-1] * wf * gf - xf * rstd * stats) * (rstd / x.shape[-1])).to(x.dtype)
    dw = None if weight is None else (gf * xf * rstd).reshape(-1, x.shape[-1]).sum(0).to(weight.dtype)
    return dx, dw


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y, rstd = _norm_rows(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _norm_grads(grad, x, weight, rstd)
        return dx, dw, None


def _single_node_norm(self, hidden_states):
    return _Norm.apply(hidden_states, self.weight if self.with_scale else None, self.eps)


class _EagerAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attention, residual, post_w, pre_w, experts_w, post_eps, pre_eps, experts_eps):
        normed, post_rstd = _norm_rows(attention, post_w, post_eps)
        hidden = residual + normed
        pre, pre_rstd = _norm_rows(hidden, pre_w, pre_eps)
        flat = hidden.view(-1, hidden.shape[-1])
        experts, experts_rstd = _norm_rows(flat, experts_w, experts_eps)
        ctx.save_for_backward(attention, hidden, post_w, pre_w, experts_w, post_rstd, pre_rstd, experts_rstd)
        return hidden, flat, pre, experts

    @staticmethod
    def backward(ctx, residual_grad, router_grad, pre_grad, experts_grad):
        attention, hidden, post_w, pre_w, experts_w, post_rstd, pre_rstd, experts_rstd = ctx.saved_tensors
        pre_dx, pre_dw = _norm_grads(pre_grad, hidden, pre_w, pre_rstd)
        flat = hidden.view(-1, hidden.shape[-1])
        experts_dx, experts_dw = _norm_grads(experts_grad, flat, experts_w, experts_rstd)
        total = _residual_sum(residual_grad, (router_grad + experts_dx).view_as(hidden), pre_dx)
        attention_dx, post_dw = _norm_grads(total, attention, post_w, post_rstd)
        return attention_dx, total, post_dw, pre_dw, experts_dw, None, None, None


def _residual_sum(residual_grad, through_view, pre_dx):
    """The kernel's association: the residual add's gradient, then the router view's, then the pre norm's."""
    return (residual_grad + through_view) + pre_dx


class _EagerFeedForwardResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dense, experts, residual, dense_w, experts_w, post_w, scalar, dense_eps, experts_eps, post_eps):
        dense_normed, dense_rstd = _norm_rows(dense, dense_w, dense_eps)
        experts_normed, experts_rstd = _norm_rows(experts, experts_w, experts_eps)
        branches = dense_normed + experts_normed
        post, post_rstd = _norm_rows(branches, post_w, post_eps)
        ctx.save_for_backward(dense, experts, branches, dense_w, experts_w, post_w, scalar)
        ctx.rstd = dense_rstd, experts_rstd, post_rstd
        return (residual + post) * scalar

    @staticmethod
    def backward(ctx, grad):
        dense, experts, branches, dense_w, experts_w, post_w, scalar = ctx.saved_tensors
        dense_rstd, experts_rstd, post_rstd = ctx.rstd
        residual_grad = (grad * scalar).to(grad.dtype)
        branches_grad, post_dw = _norm_grads(residual_grad, branches, post_w, post_rstd)
        dense_dx, dense_dw = _norm_grads(branches_grad, dense, dense_w, dense_rstd)
        experts_dx, experts_dw = _norm_grads(branches_grad, experts, experts_w, experts_rstd)
        return dense_dx, experts_dx, residual_grad, dense_dw, experts_dw, post_dw, None, None, None, None


def _eager_attention_residual(attention, residual, weights, eps):
    return _EagerAttentionResidual.apply(attention, residual, *weights, *eps)


def _eager_feed_forward_residual(dense, experts, residual, weights, eps, layer_scalar):
    return _EagerFeedForwardResidual.apply(dense, experts, residual, *weights, layer_scalar, *eps)


@pytest.fixture
def eager_kernels(monkeypatch):
    """Single-node norms on both sides and the kernels' recipe in eager form behind the replacement's calls."""
    monkeypatch.setattr(gemma4_modeling.Gemma4RMSNorm, "forward", _single_node_norm)
    monkeypatch.setattr(gemma4, "attention_residual_norms", _eager_attention_residual)
    monkeypatch.setattr(gemma4, "feed_forward_residual_norms", _eager_feed_forward_residual)


def _step(layer, forward) -> list[torch.Tensor]:
    """The layer's output, then the gradients of its input and of every parameter."""
    layer.zero_grad(set_to_none=True)
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(2, _TOKENS // 2, _HIDDEN, generator=generator).to(torch.bfloat16).requires_grad_()
    positions = torch.arange(_TOKENS // 2)[None].expand(2, -1)
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(layer.config)
    cos, sin = rotary(hidden, positions, "full_attention")
    out = forward(layer, hidden, position_embeddings=(cos, sin), position_ids=positions, shared_kv_states={})
    out.backward(torch.randn(out.shape, generator=generator).to(out.dtype))
    return [out.detach(), hidden.grad, *(p.grad for p in layer.parameters())]


def _differing(got: list[torch.Tensor], want: list[torch.Tensor]) -> list[int]:
    assert len(got) == len(want)
    return [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if not torch.equal(a, b)]


def test_the_replacement_is_upstreams_bit_for_bit(eager_kernels):
    layer = _layer(liger_norms=False)
    want = _step(layer, UPSTREAM_DECODER_FORWARD)
    assert not _differing(_step(layer, gemma4._sandwich_decoder_forward), want)


def test_the_check_sees_the_residual_gradient_summed_out_of_order(eager_kernels, monkeypatch):
    """Summing the pre norm's gradient before the router view's rounds differently from upstream's autograd."""
    monkeypatch.setitem(globals(), "_residual_sum", lambda residual, view, pre: (residual + pre) + view)
    layer = _layer(liger_norms=False)
    want = _step(layer, UPSTREAM_DECODER_FORWARD)
    assert _differing(_step(layer, gemma4._sandwich_decoder_forward), want)


@pytest.mark.parametrize("unvectorized_calls", [{0}, {1}, {2}], ids=["attention", "dense", "experts"])
def test_a_misaligned_branch_output_runs_upstreams_ops(eager_kernels, monkeypatch, unvectorized_calls):
    """An attention output torch's norm reads unvectorized runs upstream's whole remainder, a feed-forward one the
    feed-forward side, each upstream's bit for bit."""
    calls = []

    def vectorizable(tensor):
        calls.append(tensor)
        return len(calls) - 1 not in unvectorized_calls

    monkeypatch.setattr(gemma4, "is_vectorizable", vectorizable)
    monkeypatch.setattr(gemma4, "_refusals_logged", set())
    layer = _layer(liger_norms=False)
    want = _step(layer, UPSTREAM_DECODER_FORWARD)
    assert not _differing(_step(layer, gemma4._sandwich_decoder_forward), want)


def test_the_self_check_passes_the_kernels_recipe(eager_kernels):
    assert gemma4._sandwich_mismatch(_layer(liger_norms=False), torch.device("cpu"), torch.bfloat16) is None


class _GradScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


@pytest.mark.parametrize(
    ("side", "stage"),
    [
        ("attention", "output"),
        ("attention", "input gradient"),
        ("attention", "weight gradient"),
        ("feed_forward", "output"),
        ("feed_forward", "input gradient"),
        ("feed_forward", "weight gradient"),
    ],
)
def test_the_self_check_names_the_stage_that_differs(eager_kernels, monkeypatch, side, stage):
    eager = {"attention": _eager_attention_residual, "feed_forward": _eager_feed_forward_residual}[side]

    def perturbed(*args):
        args = list(args)
        if stage == "input gradient":
            args[0] = _GradScale.apply(args[0], 2.0)
        if stage == "weight gradient":
            weights = list(args[3] if side == "feed_forward" else args[2])
            weights[0] = _GradScale.apply(weights[0], 2.0)
            args[3 if side == "feed_forward" else 2] = tuple(weights)
        outputs = eager(*args)
        if stage == "output":
            return tuple(o * 2 for o in outputs) if isinstance(outputs, tuple) else outputs * 2
        return outputs

    monkeypatch.setattr(gemma4, f"{side}_residual_norms", perturbed)
    found = gemma4._sandwich_mismatch(_layer(liger_norms=False), torch.device("cpu"), torch.bfloat16)
    label = {"attention": "attention side", "feed_forward": "feed-forward side"}[side]
    assert found == f"{label} {stage}", found


def test_a_mismatched_form_sends_its_layers_to_upstream_with_a_warning(monkeypatch, caplog):
    layers = [_layer(), _layer(seed=1)]
    other = _layer(seed=2)
    assert gemma4._sandwich_refusal(layers[0], torch.zeros(1, dtype=torch.bfloat16)) is None
    monkeypatch.setattr(gemma4, "_sandwich_mismatch", lambda layer, device, dtype: "feed-forward side output")
    forms = {(torch.device("cpu"), torch.bfloat16, _HIDDEN): layers}
    with caplog.at_level(logging.WARNING, logger=gemma4.__name__):
        gemma4._route_sandwich_mismatches_upstream(forms)
    assert all("feed-forward side output" in getattr(layer, gemma4._SANDWICH_MISMATCH_ATTR) for layer in layers)
    assert not hasattr(other, gemma4._SANDWICH_MISMATCH_ATTR)
    assert "on the 2 layers of this form" in caplog.text
    assert gemma4._sandwich_refusal(layers[0], torch.zeros(1, dtype=torch.bfloat16)) is not None


def test_the_warm_up_plans_each_compute_dtype_of_cuda_moe_layers(monkeypatch):
    """fp32 weights reach the kernels in bf16 and fp16 under a mixed-precision policy; a dense layer reaches none."""
    moe, dense = _layer(), _layer(enable_moe_block=False)
    moe.float()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda", 0)))
    forms = gemma4._sandwich_forms(nn.ModuleList([moe, dense]))
    assert sorted(forms, key=str) == sorted(
        ((torch.device("cuda", 0), dtype, _HIDDEN) for dtype in (torch.float32, torch.bfloat16, torch.float16)),
        key=str,
    )
    assert all(layers == [moe] for layers in forms.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
