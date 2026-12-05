"""Gemma 4's text attention (per-head q/k/v RMSNorms and rotary), its MoE decoder layer's sandwich norms and residual
adds, and its router's input norm and per-expert scale on fused kernels, bit for bit what upstream computes. An input off
CUDA or in fp64, a norm off torch's fused RMSNorm, a sharded weight, or a form the load-time self-check finds off
upstream's bits runs upstream's own ops; ``HALO_GEMMA4_HEAD_NORM_ROTARY=0``, ``HALO_GEMMA4_SANDWICH_NORMS=0`` and
``HALO_GEMMA4_ROUTER_KERNELS=0`` leave upstream's."""

import functools
import logging
import operator
from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.head_norm_rotary import (
    HeadNormLaunch,
    head_rms_norm_rotary,
    key_value_rms_norm_rotary,
    warm_head_norm_rotary_kernels,
)
from halo.kernels.index_gather import index_gather, warm_index_gather
from halo.kernels.raw_bits import same_bits
from halo.kernels.sandwich_norms import (
    attention_residual_norms,
    feed_forward_residual_norms,
    is_vectorizable,
    router_input_norm,
    warm_router_input_norm_kernels,
    warm_sandwich_norm_kernels,
)
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forwards transformers ships, before apply_gemma4_patches replaces them.
UPSTREAM_ATTENTION_FORWARD = gemma4_modeling.Gemma4TextAttention.forward
UPSTREAM_DECODER_FORWARD = gemma4_modeling.Gemma4TextDecoderLayer.forward
UPSTREAM_ROUTER_FORWARD = gemma4_modeling.Gemma4TextRouter.forward

_UPSTREAM_PARAMETERS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "shared_kv_states",
    "cache",
    "kwargs",
)
_PATCHED_ATTR = "_halo_head_norm_rotary"
# Set on an attention layer whose kernel forms the self-check found off upstream's bits: the reason it runs upstream's.
_MISMATCH_ATTR = "_halo_head_norm_rotary_mismatch"

_UPSTREAM_DECODER_PARAMETERS = (
    "self",
    "hidden_states",
    "per_layer_input",
    "shared_kv_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)
_SANDWICH_PATCHED_ATTR = "_halo_sandwich_norms"
# Set on a decoder layer whose sandwich-norm form the self-check found off upstream's bits.
_SANDWICH_MISMATCH_ATTR = "_halo_sandwich_norms_mismatch"
# The decoder layer's norms the two sandwich kernels take, in their argument order.
_ATTENTION_NORMS = ("post_attention_layernorm", "pre_feedforward_layernorm", "pre_feedforward_layernorm_2")
_FEED_FORWARD_NORMS = ("post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "post_feedforward_layernorm")
_SANDWICH_NORMS = _ATTENTION_NORMS + _FEED_FORWARD_NORMS
_UPSTREAM_ROUTER_PARAMETERS = ("self", "hidden_states")
_ROUTER_PATCHED_ATTR = "_halo_router_kernels"
_ROUTER_MISMATCH_ATTR = "_halo_router_input_mismatch"
_attention_side_norms = operator.attrgetter(*_ATTENTION_NORMS)
_feed_forward_side_norms = operator.attrgetter(*_FEED_FORWARD_NORMS)
# On a layer: its _NormVerdict, which reads nothing a step changes.
_VERDICT_ATTR = "_halo_norm_verdict"
_UNVECTORIZED = (
    "Gemma4TextDecoderLayer runs upstream's ops past a branch output torch's fused RMSNorm reads with its unvectorized "
    "kernel, whose arithmetic the sandwich kernels do not reproduce: misaligned activations"
)

_refusals_logged: set[str] = set()


class _NormVerdict(NamedTuple):
    """What a layer's norm modules decide for every call: the self-check's mark or why the kernels' arithmetic is not
    theirs (``None`` when it is), and the named norms whose weights each call still checks, as FSDP2 swaps them."""

    norms: tuple[nn.Module | None, ...]
    refusal: str | None
    weighted: tuple[tuple[str, nn.Module], ...]


def _standing_verdict(
    layer: nn.Module,
    norms: tuple[nn.Module | None, ...],
    derive: Callable[[nn.Module], tuple[str | None, tuple[tuple[str, nn.Module], ...]]],
) -> _NormVerdict:
    """``layer``'s verdict, derived once while its norm modules are ``norms``: a swapped norm derives it again."""
    verdict = layer.__dict__.get(_VERDICT_ATTR)
    if verdict is None or verdict.norms != norms:
        verdict = _NormVerdict(norms, *derive(layer))
        layer.__dict__[_VERDICT_ATTR] = verdict
    return verdict


def _mark_mismatch(layer: nn.Module, attr: str, reason: str) -> None:
    setattr(layer, attr, reason)
    layer.__dict__.pop(_VERDICT_ATTR, None)


def _attention_norms(attention: nn.Module) -> tuple[nn.Module | None, ...]:
    # A KV-shared layer builds no key or value norm.
    modules = attention._modules
    return modules.get("q_norm"), modules.get("k_norm"), modules.get("v_norm")


def _sandwich_norms(layer: nn.Module) -> tuple[nn.Module | None, ...]:
    # A dense layer builds no expert-side norms.
    modules = layer._modules
    return tuple(modules.get(name) for name in _SANDWICH_NORMS)


def _weight(norm: nn.Module) -> torch.Tensor | None:
    return norm.weight if norm.with_scale else None


def _kernel_calls(attention: nn.Module) -> tuple[tuple[str, bool, bool], ...]:
    """``(norm, rotates, emits values)`` of each kernel call :func:`_fused_attention_forward` makes for ``attention``."""
    if attention.is_kv_shared_layer:
        return (("q_norm", True, False),)
    if attention.v_proj is None:
        return ("q_norm", True, False), ("k_norm", True, True)
    return ("q_norm", True, False), ("k_norm", True, False), ("v_norm", False, False)


def _arithmetic_refusal(attention: nn.Module) -> str | None:
    """Why the kernels' arithmetic is not ``attention``'s norms', or ``None``."""
    if not attention.is_kv_shared_layer and attention.v_proj is None and attention.v_norm.with_scale:
        return "v_norm carries a scale, which the kernel reading values off the key projection does not apply"
    for name, _rotates, emits_values in _kernel_calls(attention):
        for norm_name in (name, "v_norm") if emits_values else (name,):
            norm = getattr(attention, norm_name)
            # Halo's Liger norm (use_liger_kernel) runs torch's fused F.rms_norm, the arithmetic the kernels reproduce.
            if getattr(norm, "native_rms_casting_mode", None) != "gemma":
                return (
                    f"{norm_name} runs {type(norm).__name__}'s own arithmetic, not torch's fused RMSNorm in Gemma's "
                    "casting (use_liger_kernel), which the kernels reproduce bit for bit"
                )
    return None


def _attention_verdict(attention: nn.Module) -> tuple[str | None, tuple[tuple[str, nn.Module], ...]]:
    refusal = getattr(attention, _MISMATCH_ATTR, None) or _arithmetic_refusal(attention)
    named = ((name, getattr(attention, name)) for name, _rotates, _emits_values in _kernel_calls(attention))
    return refusal, tuple((name, norm) for name, norm in named if norm.with_scale)


def _kernel_refusal(attention: nn.Module, device: torch.device) -> str | None:
    """Why the kernels cannot stand in for ``attention``'s norms bit for bit, or ``None``."""
    verdict = _standing_verdict(attention, _attention_norms(attention), _attention_verdict)
    if verdict.refusal is not None:
        return verdict.refusal
    for name, norm in verdict.weighted:
        weight = norm.weight
        # By exact type, as a DTensor is a subclass and this layer imports no torch.distributed: a norm that is its own
        # FSDP2 unit holds a DTensor shard until its forward's all-gather, which the kernels bypass.
        if type(weight) is not nn.Parameter:
            return f"{name}.weight is a {type(weight).__name__}, not a plain Parameter, outside the norm's own forward"
        if weight.shape != (attention.head_dim,) or weight.device != device:
            return (
                f"{name}.weight has shape {tuple(weight.shape)} on {weight.device}, not the head width "
                f"[{attention.head_dim}] on the projection's device {device}"
            )
    return None


def _fused_attention_forward(
    self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=None, **kwargs
):
    """``Gemma4TextAttention.forward`` (transformers ~5.24) with each norm, rotary and transpose chain in one kernel."""
    input_shape = hidden_states.shape[:-1]
    cos, sin = position_embeddings
    query_states = head_rms_norm_rotary(
        self.q_proj(hidden_states), self.head_dim, self.q_norm.eps, _weight(self.q_norm), cos, sin
    )
    if self.is_kv_shared_layer:
        key_states, value_states = shared_kv_states[self.layer_type]
    else:
        if self.v_proj is None:
            key_states, value_states = key_value_rms_norm_rotary(
                self.k_proj(hidden_states), self.head_dim, self.k_norm.eps, _weight(self.k_norm), cos, sin,
                self.v_norm.eps,
            )  # fmt: skip
        else:
            key_states = head_rms_norm_rotary(
                self.k_proj(hidden_states), self.head_dim, self.k_norm.eps, _weight(self.k_norm), cos, sin
            )
            value_states = head_rms_norm_rotary(
                self.v_proj(hidden_states), self.head_dim, self.v_norm.eps, _weight(self.v_norm)
            )
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    if self.store_full_length_kv:
        shared_kv_states[self.layer_type] = key_states, value_states
    attention_interface = gemma4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, gemma4_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def _compute_dtypes(stored: torch.dtype) -> tuple[torch.dtype, ...]:
    """fp32 storage computes in bf16 or fp16 under autocast or an FSDP2 mixed-precision policy."""
    return (stored, torch.bfloat16, torch.float16) if stored == torch.float32 else (stored,)


def _named_kernel_launches(attention: nn.Module) -> Iterator[tuple[str, HeadNormLaunch]]:
    """``(norm, form)`` of each kernel form :func:`_fused_attention_forward` runs for ``attention``, at every compute
    dtype of its projections. A mixed-precision policy casts the norm weights and the rotary tables with them; autocast
    leaves both stored, the tables in the embedding's dtype, which a load stores like the projections."""
    stored = attention.q_proj.weight.dtype
    for name, rotates, emits_values in _kernel_calls(attention):
        norm = getattr(attention, name)
        stored_weight = norm.weight.dtype if norm.with_scale else None
        for dtype in _compute_dtypes(stored):
            for weight_dtype, table_dtype in ((dtype, dtype), (stored_weight, stored)):
                launch = HeadNormLaunch(
                    dtype,
                    weight_dtype if norm.with_scale else None,
                    table_dtype if rotates else None,
                    attention.head_dim,
                    emits_values,
                )
                yield name, launch


class _WeightOverride:
    """A norm's attributes with ``weight`` in place of its own, for the norm's forward to read."""

    def __init__(self, norm: nn.Module, weight: torch.Tensor | None):
        self._norm = norm
        self.weight = weight

    def __getattr__(self, name: str):
        return getattr(self._norm, name)


def _stock_norm(norm: nn.Module, weight: torch.Tensor | None) -> Callable[[torch.Tensor], torch.Tensor]:
    """``norm``'s own forward over ``weight``, called outside its module hooks so no FSDP2 unshard runs."""
    forward = norm.forward
    function = forward.func if isinstance(forward, functools.partial) else type(norm).forward
    return functools.partial(function, _WeightOverride(norm, weight))


def _with_zero_rows(cotangent: torch.Tensor, dim: int) -> torch.Tensor:
    """``cotangent`` with token 3 along ``dim`` all ``-0.0`` and token 7 all ``+0.0``, as a padded token's gradient."""
    cotangent.select(dim, 3).fill_(-0.0)
    cotangent.select(dim, 7).fill_(0.0)
    return cotangent


def _kernel_mismatch(attention: nn.Module, name: str, device: torch.device, launch: HeadNormLaunch) -> str | None:
    """The first of output, input gradient and weight gradient where ``launch`` differs from upstream's chain over
    ``attention``'s ``name`` norm (its norm, rotary and transpose) on a seeded probe, or ``None``. Leaves nothing
    behind."""
    generator = torch.Generator().manual_seed(0)

    def probe(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(device=device, dtype=dtype)

    head_dim, norm = launch.head_dim, getattr(attention, name)
    # Two heads over 37 tokens: past one tile of rows and off a tile multiple. A token of zeros and tokens of -0.0 and
    # +0.0 gradient hold every signed zero to torch's.
    x = probe(1, 37, 2 * head_dim, dtype=launch.dtype)
    x[0, 5] = 0.0
    x.requires_grad_()
    weight = None
    if launch.weight_dtype is not None:
        weight = (1 + 0.1 * probe(head_dim, dtype=torch.float32)).to(launch.weight_dtype).requires_grad_()
    cos = sin = None
    if launch.table_dtype is not None:
        angles = probe(1, 37, head_dim // 2, dtype=torch.float32).repeat(1, 1, 2)
        cos, sin = angles.cos().to(launch.table_dtype), angles.sin().to(launch.table_dtype)
    if launch.emit_values:
        fused = key_value_rms_norm_rotary(x, head_dim, norm.eps, weight, cos, sin, attention.v_norm.eps)
    else:
        fused = (head_rms_norm_rotary(x, head_dim, norm.eps, weight, cos, sin),)
    heads = x.view(1, 37, 2, head_dim)
    keys = _stock_norm(norm, weight)(heads)
    if cos is not None:
        keys = gemma4_modeling.apply_rotary_pos_emb(keys, cos, sin, unsqueeze_dim=2)
    stock = (keys.transpose(1, 2),)
    if launch.emit_values:
        stock += (_stock_norm(attention.v_norm, None)(heads).transpose(1, 2),)
    inputs = (x,) if weight is None else (x, weight)
    cotangents = [_with_zero_rows(probe(*out.shape, dtype=out.dtype), dim=2) for out in fused]
    fused_grads = torch.autograd.grad(fused, inputs, cotangents)
    stock_grads = torch.autograd.grad(stock, inputs, cotangents)
    stages = (
        ("output", fused, stock),
        ("input gradient", fused_grads[:1], stock_grads[:1]),
        ("weight gradient", fused_grads[1:], stock_grads[1:]),
    )
    for stage, got, want in stages:
        if not all(same_bits(a, b) for a, b in zip(got, want, strict=True)):
            return stage
    return None


def _route_mismatches_upstream(reached: dict[tuple[torch.device, HeadNormLaunch], dict[nn.Module, str]]) -> None:
    """Probe each kernel form in ``reached`` (to the layers reaching it, each with the norm it reaches it through) once,
    against the first layer whose norms the kernels' arithmetic serves, and mark every such layer reaching a form that
    differs to run upstream's forward, with a warning."""
    for (device, launch), users in sorted(reached.items(), key=lambda item: str(item[0])):
        served = [(attention, name) for attention, name in users.items() if _arithmetic_refusal(attention) is None]
        if not served:
            continue
        stage = _kernel_mismatch(*served[0], device, launch)
        if stage is None:
            continue
        reason = f"the fused head-norm kernels' {stage} differs from upstream's on {device} at {launch}"
        logger.warning(
            "Gemma4TextAttention runs upstream's forward on the %d layers reaching this kernel form: %s. Training "
            "proceeds bit for bit with upstream on them, without the fused kernels' speed.",
            len(served),
            reason,
        )
        for attention, _name in served:
            _mark_mismatch(attention, _MISMATCH_ATTR, reason)


def warm_gemma4_attention_kernels(model: nn.Module) -> None:
    """Compile the fused head-norm kernels each CUDA attention of ``model`` runs, forward and backward, with and without
    the norm weight's gradient, so neither a step nor a later freeze compiles one; then hold each form to upstream's
    bits (another GPU's code generation may contract a multiply-add otherwise). Rank-local, no collective: the verdict
    depends on the GPU model, the build and the seeded probe alone, and a rank whose verdict differed would still take
    the same collectives."""
    reached: dict[tuple[torch.device, HeadNormLaunch], dict[nn.Module, str]] = {}
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention) and module.q_proj.weight.device.type == "cuda":
            for name, launch in _named_kernel_launches(module):
                if launch.dtype != torch.float64:
                    reached.setdefault((module.q_proj.weight.device, launch), {}).setdefault(module, name)
    for device, launch in sorted(reached, key=str):
        warm_head_norm_rotary_kernels(device, launch)
    _route_mismatches_upstream(reached)


def _sandwich_arithmetic_refusal(layer: nn.Module) -> str | None:
    """Why the sandwich kernels' layout or arithmetic is not ``layer``'s, or ``None``."""
    if not layer.enable_moe_block or layer.hidden_size_per_layer_input:
        return "the layer is dense or takes per-layer inputs, a layout the sandwich kernels do not cover"
    for name, norm in zip(_SANDWICH_NORMS, _sandwich_norms(layer), strict=True):
        if getattr(norm, "native_rms_casting_mode", None) != "gemma" or not norm.with_scale:
            return (
                f"{name} runs {type(norm).__name__}'s own arithmetic, not torch's fused RMSNorm in Gemma's casting with "
                "a weight (use_liger_kernel), which the sandwich kernels reproduce bit for bit"
            )
    return None


def _sandwich_verdict(layer: nn.Module) -> tuple[str | None, tuple[tuple[str, nn.Module], ...]]:
    refusal = getattr(layer, _SANDWICH_MISMATCH_ATTR, None) or _sandwich_arithmetic_refusal(layer)
    return refusal, tuple(zip(_SANDWICH_NORMS, _sandwich_norms(layer), strict=True))


def _sandwich_refusal(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    """Why the sandwich kernels cannot stand in for ``layer``'s norms and residual adds on ``hidden_states`` bit for
    bit, or ``None``."""
    verdict = _standing_verdict(layer, _sandwich_norms(layer), _sandwich_verdict)
    if verdict.refusal is not None:
        return verdict.refusal
    device, dtype = hidden_states.device, hidden_states.dtype
    if torch.is_autocast_enabled(device.type):
        return "autocast is on, under which upstream's norms and adds mix dtypes the sandwich kernels do not"
    for name, norm in verdict.weighted:
        weight = norm.weight
        # By exact type: a DTensor shard is a subclass, and FSDP2 leaves one outside its unit's forward.
        if type(weight) is not nn.Parameter:
            return f"{name}.weight is a {type(weight).__name__}, not a plain Parameter"
        if weight.shape != (layer.hidden_size,) or weight.dtype != dtype or weight.device != device:
            return (
                f"{name}.weight is {weight.dtype} [{', '.join(map(str, weight.shape))}] on {weight.device}, not the "
                f"hidden states' {dtype} [{layer.hidden_size}] on {device}"
            )
    scalar = layer.layer_scalar
    if scalar.numel() != 1 or scalar.device != device or scalar.requires_grad:
        return "layer_scalar is not one element on the hidden states' device without a gradient"
    return None


def _norm_weights(norms: tuple[nn.Module, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(norm.weight for norm in norms)


def _norm_eps(norms: tuple[nn.Module, ...]) -> tuple[float, ...]:
    return tuple(norm.eps for norm in norms)


def _upstream_feed_forward_residual(
    norms: tuple[Callable, ...], layer_scalar: torch.Tensor, dense, experts, residual
) -> torch.Tensor:
    """Upstream's ops from the feed-forward branches to the layer's output, over ``norms`` (dense post, expert post,
    outer post)."""
    hidden_states = norms[0](dense) + norms[1](experts)
    hidden_states = residual + norms[2](hidden_states)
    hidden_states *= layer_scalar
    return hidden_states


def _upstream_after_attention(layer: nn.Module, attention, residual) -> torch.Tensor:
    """Upstream's ops from the attention output to the layer's output, the router's view made where upstream makes it,
    so autograd sums the residual's gradient in upstream's order."""
    residual = residual + layer.post_attention_layernorm(attention)
    dense = layer.mlp(layer.pre_feedforward_layernorm(residual))
    flat = residual.reshape(-1, residual.shape[-1])
    _, top_k_weights, top_k_index = layer.router(flat)
    experts = layer.experts(layer.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights)
    return _upstream_feed_forward_residual(
        _feed_forward_side_norms(layer), layer.layer_scalar, dense, experts.reshape(residual.shape), residual
    )


def _sandwich_decoder_forward(
    self,
    hidden_states,
    per_layer_input=None,
    shared_kv_states=None,
    position_embeddings=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    **kwargs,
):
    """``Gemma4TextDecoderLayer.forward`` (transformers ~5.24) of a MoE layer without per-layer inputs, its sandwich
    norms and residual adds on the fused kernels; every submodule still runs through its own call."""
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    if not is_vectorizable(hidden_states):
        warn_once(logger, _refusals_logged, "attention", "%s", _UNVECTORIZED)
        return _upstream_after_attention(self, hidden_states, residual)
    attention_norms = _attention_side_norms(self)
    residual, router_input, hidden_states, experts_input = attention_residual_norms(
        hidden_states, residual, _norm_weights(attention_norms), _norm_eps(attention_norms)
    )
    dense = self.mlp(hidden_states)
    _, top_k_weights, top_k_index = self.router(router_input)
    experts = self.experts(experts_input, top_k_index, top_k_weights).reshape(residual.shape)
    feed_forward_norms = _feed_forward_side_norms(self)
    if not (is_vectorizable(dense) and is_vectorizable(experts)):
        warn_once(logger, _refusals_logged, "feed_forward", "%s", _UNVECTORIZED)
        return _upstream_feed_forward_residual(feed_forward_norms, self.layer_scalar, dense, experts, residual)
    return feed_forward_residual_norms(
        dense, experts, residual, _norm_weights(feed_forward_norms), _norm_eps(feed_forward_norms), self.layer_scalar
    )


def _sandwich_mismatch(layer: nn.Module, device: torch.device, dtype: torch.dtype) -> str | None:
    """The first stage (attention side or feed-forward side: output, input gradient, weight gradient) where the sandwich
    kernels differ from upstream's ops over ``layer``'s norms on a seeded probe in ``dtype``, or ``None``. Leaves nothing
    behind."""
    generator = torch.Generator().manual_seed(0)
    width = layer.hidden_size

    def probe(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*shape, generator=generator)).to(device=device, dtype=dtype)

    def leaves(count: int) -> list[torch.Tensor]:
        # Three tokens past one, 37 rows: off every tile, past torch's smallest weight-gradient row switch. A row of
        # zeros in every leaf reaches each norm as a zero input.
        rows = [probe(1, 37, width, scale=3.0) for _ in range(count)]
        for row in rows:
            row[0, 5] = 0.0
        return [row.requires_grad_() for row in rows]

    def weights() -> list[torch.Tensor]:
        return [(1 + probe(width, scale=0.1)).requires_grad_() for _ in range(3)]

    def compare(side: str, fused, stock, inputs, cotangents) -> str | None:
        # The last three inputs are the norm weights.
        got = (*fused, *torch.autograd.grad(fused, inputs, cotangents))
        want = (*stock, *torch.autograd.grad(stock, inputs, cotangents))
        count, weights_at = len(fused), len(fused) + len(inputs) - 3
        stages = (("output", 0, count), ("input gradient", count, weights_at), ("weight gradient", weights_at, None))
        for stage, start, stop in stages:
            if not all(same_bits(a, b) for a, b in zip(got[start:stop], want[start:stop], strict=True)):
                return f"{side} {stage}"
        return None

    attention, residual = leaves(2)
    attention_weights = weights()
    attention_norms = _attention_side_norms(layer)
    post, pre, experts_norm = (_stock_norm(n, w) for n, w in zip(attention_norms, attention_weights, strict=True))
    fused = attention_residual_norms(attention, residual, tuple(attention_weights), _norm_eps(attention_norms))
    # Upstream's order: the pre-feed-forward norm before the router's view, the residual's own gradient first.
    hidden = residual + post(attention)
    pre_out = pre(hidden)
    flat = hidden.reshape(-1, width)
    stock = (hidden, flat, pre_out, experts_norm(flat))
    cotangents = [_with_zero_rows(probe(*out.shape, scale=1e-3), dim=-2) for out in fused]
    stage = compare("attention side", fused, stock, [attention, residual, *attention_weights], cotangents)
    if stage is not None:
        return stage
    dense, experts, residual = leaves(3)
    feed_forward_weights = weights()
    feed_forward_norms = _feed_forward_side_norms(layer)
    norms = tuple(_stock_norm(n, w) for n, w in zip(feed_forward_norms, feed_forward_weights, strict=True))
    scalar = probe(1, scale=0.5)
    eps = _norm_eps(feed_forward_norms)
    fused = (feed_forward_residual_norms(dense, experts, residual, tuple(feed_forward_weights), eps, scalar),)
    stock = (_upstream_feed_forward_residual(norms, scalar, dense, experts, residual),)
    inputs = [dense, experts, residual, *feed_forward_weights]
    return compare("feed-forward side", fused, stock, inputs, [_with_zero_rows(probe(1, 37, width, scale=1e-3), -2)])


def _sandwich_forms(model: nn.Module) -> dict[tuple[torch.device, torch.dtype, int], list[nn.Module]]:
    """Each ``(device, compute dtype, width)`` the sandwich kernels run at on ``model``'s CUDA MoE decoder layers, to
    the layers reaching it."""
    forms: dict[tuple[torch.device, torch.dtype, int], list[nn.Module]] = {}
    for module in model.modules():
        if not isinstance(module, gemma4_modeling.Gemma4TextDecoderLayer) or _sandwich_arithmetic_refusal(module):
            continue
        weight = module.post_attention_layernorm.weight
        if weight.device.type == "cuda":
            for dtype in _compute_dtypes(weight.dtype):
                forms.setdefault((weight.device, dtype, module.hidden_size), []).append(module)
    return forms


def _route_sandwich_mismatches_upstream(forms: dict[tuple[torch.device, torch.dtype, int], list[nn.Module]]) -> None:
    """Probe each form once on its first layer and mark every layer of a form that differs to run upstream's forward,
    with a warning."""
    for (device, dtype, width), layers in sorted(forms.items(), key=lambda item: str(item[0])):
        stage = _sandwich_mismatch(layers[0], device, dtype)
        if stage is None:
            continue
        reason = f"the sandwich kernels' {stage} differs from upstream's on {device} in {dtype} at width {width}"
        logger.warning(
            "Gemma4TextDecoderLayer runs upstream's forward on the %d layers of this form: %s. Training proceeds bit "
            "for bit with upstream on them, without the fused kernels' speed.",
            len(layers),
            reason,
        )
        for layer in layers:
            _mark_mismatch(layer, _SANDWICH_MISMATCH_ATTR, reason)


def warm_gemma4_sandwich_norm_kernels(model: nn.Module) -> None:
    """Compile the sandwich kernels each CUDA MoE decoder layer of ``model`` runs, at every compute dtype of its norm
    weights, then hold each form to upstream's bits. Rank-local, no collective, as the head-norm self-check."""
    forms = _sandwich_forms(model)
    for device, dtype, width in sorted(forms, key=str):
        warm_sandwich_norm_kernels(device, dtype, width)
    _route_sandwich_mismatches_upstream(forms)


def _router_input_arithmetic_refusal(router: nn.Module) -> str | None:
    """Why the router input kernel's arithmetic is not ``router``'s norm's, or ``None``."""
    norm = router.norm
    if getattr(norm, "native_rms_casting_mode", None) is None or norm.with_scale:
        return (
            f"router.norm runs {type(norm).__name__}'s own arithmetic, not torch's fused weightless RMSNorm "
            "(use_liger_kernel), which the router input kernel reproduces bit for bit"
        )
    return None


def _router_input_refusal(router: nn.Module, hidden_states: torch.Tensor) -> str | None:
    """Why the router input kernel cannot stand in for ``router``'s norm, scale and scalar on ``hidden_states`` bit for
    bit, or ``None``."""
    refusal = getattr(router, _ROUTER_MISMATCH_ATTR, None) or _router_input_arithmetic_refusal(router)
    if refusal is not None:
        return refusal
    device, dtype, width = hidden_states.device, hidden_states.dtype, hidden_states.shape[-1]
    if torch.is_autocast_enabled(device.type):
        return (
            "autocast is on, under which upstream's router norm and scale mix dtypes the router input kernel does not"
        )
    scale = router.scale
    # By exact type: a DTensor shard is a subclass, and FSDP2 leaves one outside its unit's forward.
    if type(scale) is not nn.Parameter:
        return f"router.scale is a {type(scale).__name__}, not a plain Parameter"
    if scale.shape != (width,) or scale.dtype != dtype or scale.device != device:
        return (
            f"router.scale is {scale.dtype} [{', '.join(map(str, scale.shape))}] on {scale.device}, not the hidden "
            f"states' {dtype} [{width}] on {device}"
        )
    if not is_vectorizable(hidden_states):
        return "the router's input is misaligned, which torch's fused norm reads with its unvectorized kernel"
    return None


def _router_forward(self, hidden_states):
    """``Gemma4TextRouter.forward`` (transformers ~5.24) with the norm, scale and scalar on the router input kernel and
    the per-expert scale gathered by :func:`index_gather`, whose backward sums each expert's gradient as torch's does,
    on a program per expert."""
    refusal = "off CUDA or in fp64"
    if hidden_states.is_cuda and hidden_states.dtype != torch.float64:
        refusal = _router_input_refusal(self, hidden_states)
        if refusal is not None:
            warn_once(
                logger, _refusals_logged, refusal, "Gemma4TextRouter runs upstream's norm and scale where %s", refusal
            )
    if refusal is None:
        hidden_states = router_input_norm(hidden_states, self.scale, self.scalar_root_size, self.norm.eps)
    else:
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * index_gather(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def _router_input_mismatch(router: nn.Module, device: torch.device, dtype: torch.dtype) -> str | None:
    """The first stage (output, input gradient, scale gradient) where the router input kernel's raw bits differ from
    upstream's ops over ``router``'s norm on a seeded probe in ``dtype``, or ``None``. Rows of zeros, of zero gradient
    and, where ``dtype`` reaches it, of squares past fp32 hold every signed zero to torch's."""
    generator = torch.Generator().manual_seed(0)
    width = router.hidden_size
    x = 3 * torch.randn(1, 37, width, generator=generator)
    x[0, 5] = 0.0
    if torch.finfo(dtype).max > 1e30:
        x[0, 9] *= 1e30
    grad = 1e-3 * torch.randn(1, 37, width, generator=generator)
    grad[0, 3], grad[0, 7] = -0.0, 0.0
    x = x.to(device=device, dtype=dtype).requires_grad_()
    scale = (1 + 0.1 * torch.randn(width, generator=generator)).to(device=device, dtype=dtype).requires_grad_()
    grad = grad.to(device=device, dtype=dtype)
    fused = router_input_norm(x, scale, router.scalar_root_size, router.norm.eps)
    stock = _stock_norm(router.norm, None)(x) * scale * router.scalar_root_size
    got = (fused, *torch.autograd.grad(fused, (x, scale), grad))
    want = (stock, *torch.autograd.grad(stock, (x, scale), grad))
    for stage, a, b in zip(("output", "input gradient", "scale gradient"), got, want, strict=True):
        if not same_bits(a, b):
            return stage
    return None


def warm_gemma4_router_kernels(model: nn.Module) -> None:
    """Compile the router input kernel and the per-expert scale's gather backward for each CUDA router of ``model``, at
    every compute dtype of its parameters, and hold both to upstream's bits; a router input form that differs sends its
    routers to upstream's norm and scale with a warning. Rank-local, no collective, as the head-norm self-check."""
    gathers, inputs = set(), {}
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextRouter) and module.per_expert_scale.device.type == "cuda":
            scale = module.per_expert_scale
            gathers.update((scale.device, dtype, scale.numel()) for dtype in _compute_dtypes(scale.dtype))
            if _router_input_arithmetic_refusal(module) is None:
                for dtype in _compute_dtypes(module.scale.dtype):
                    inputs.setdefault((module.scale.device, dtype, module.hidden_size), []).append(module)
    for device, dtype, entries in sorted(gathers, key=str):
        warm_index_gather(device, dtype, entries)
    for (device, dtype, width), routers in sorted(inputs.items(), key=lambda item: str(item[0])):
        warm_router_input_norm_kernels(device, dtype, width)
        stage = _router_input_mismatch(routers[0], device, dtype)
        if stage is None:
            continue
        reason = f"the router input kernel's {stage} differs from upstream's on {device} in {dtype} at width {width}"
        logger.warning(
            "Gemma4TextRouter runs upstream's norm and scale on the %d routers of this form: %s. Training proceeds bit "
            "for bit with upstream on them, without the kernel's speed.",
            len(routers),
            reason,
        )
        for router in routers:
            setattr(router, _ROUTER_MISMATCH_ATTR, reason)


def _install_head_norm_rotary() -> None:
    attention = gemma4_modeling.Gemma4TextAttention
    stock = attention.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, _UPSTREAM_PARAMETERS, "_fused_attention_forward")

    @functools.wraps(stock)
    @takes_legacy_cache_names
    def forward(self, hidden_states, *args, **kwargs):
        if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
            return stock(self, hidden_states, *args, **kwargs)
        refusal = _kernel_refusal(self, hidden_states.device)
        if refusal is not None:
            warn_once(
                logger, _refusals_logged, refusal, "Gemma4TextAttention runs upstream's forward where %s", refusal
            )
            return stock(self, hidden_states, *args, **kwargs)
        return _fused_attention_forward(self, hidden_states, *args, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(attention, forward)
    register_kernel_warmup(warm_gemma4_attention_kernels)
    if is_global_main_process():
        logger.info("Patched Gemma4TextAttention.forward onto the fused head-norm rotary kernels")


def _install_sandwich_norms() -> None:
    decoder = gemma4_modeling.Gemma4TextDecoderLayer
    stock = decoder.forward
    if getattr(stock, _SANDWICH_PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, _UPSTREAM_DECODER_PARAMETERS, "_sandwich_decoder_forward")

    @functools.wraps(stock)
    @takes_legacy_cache_names
    def forward(self, hidden_states, *args, **kwargs):
        if not hidden_states.is_cuda or hidden_states.dtype == torch.float64:
            return stock(self, hidden_states, *args, **kwargs)
        refusal = _sandwich_refusal(self, hidden_states)
        if refusal is not None:
            warn_once(
                logger, _refusals_logged, refusal, "Gemma4TextDecoderLayer runs upstream's forward where %s", refusal
            )
            return stock(self, hidden_states, *args, **kwargs)
        return _sandwich_decoder_forward(self, hidden_states, *args, **kwargs)

    setattr(forward, _SANDWICH_PATCHED_ATTR, True)
    patch_layer_forward(decoder, forward)
    register_kernel_warmup(warm_gemma4_sandwich_norm_kernels)
    if is_global_main_process():
        logger.info("Patched Gemma4TextDecoderLayer.forward onto the fused sandwich-norm kernels")


def _install_router_kernels() -> None:
    router = gemma4_modeling.Gemma4TextRouter
    if getattr(router.forward, _ROUTER_PATCHED_ATTR, False):
        return
    verify_upstream_parameters(router.forward, _UPSTREAM_ROUTER_PARAMETERS, "_router_forward")
    setattr(_router_forward, _ROUTER_PATCHED_ATTR, True)
    patch_layer_forward(router, _router_forward)
    register_kernel_warmup(warm_gemma4_router_kernels)
    if is_global_main_process():
        logger.info("Patched Gemma4TextRouter.forward onto the router input and per-expert scale gather kernels")


def apply_gemma4_patches() -> None:
    """Idempotent."""
    if env_flag("HALO_GEMMA4_HEAD_NORM_ROTARY", True):
        _install_head_norm_rotary()
    if env_flag("HALO_GEMMA4_SANDWICH_NORMS", True):
        _install_sandwich_norms()
    if env_flag("HALO_GEMMA4_ROUTER_KERNELS", True):
        _install_router_kernels()
