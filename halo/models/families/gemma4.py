"""Gemma 4's text attention with its per-head q/k/v RMSNorms and rotary on the fused kernels: each projection is read once
and written head-major, bit for bit what upstream computes over torch's fused RMSNorm. An input off CUDA or in fp64, a
norm off torch's fused RMSNorm, or a norm weight its own FSDP2 unit leaves sharded runs upstream's own forward;
``HALO_GEMMA4_HEAD_NORM_ROTARY=0`` leaves upstream's class as it is."""

import functools
import logging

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
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forward transformers ships, before apply_gemma4_patches replaces it.
UPSTREAM_ATTENTION_FORWARD = gemma4_modeling.Gemma4TextAttention.forward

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

_refusals_logged: set[str] = set()


def _weight(norm: nn.Module) -> torch.Tensor | None:
    return norm.weight if norm.with_scale else None


def _kernel_calls(attention: nn.Module) -> tuple[tuple[str, bool, bool], ...]:
    """``(norm, rotates, emits values)`` of each kernel call :func:`_fused_attention_forward` makes for ``attention``."""
    if attention.is_kv_shared_layer:
        return (("q_norm", True, False),)
    if attention.v_proj is None:
        return ("q_norm", True, False), ("k_norm", True, True)
    return ("q_norm", True, False), ("k_norm", True, False), ("v_norm", False, False)


def _kernel_refusal(attention: nn.Module, device: torch.device) -> str | None:
    """Why the kernels cannot stand in for ``attention``'s norms bit for bit, or ``None``."""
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
        norm = getattr(attention, name)
        if not norm.with_scale:
            continue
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


def _kernel_launches(attention: nn.Module) -> set[HeadNormLaunch]:
    """Each form of the kernels :func:`_fused_attention_forward` runs for ``attention``, at every compute dtype of its
    projections. A mixed-precision policy casts the norm weights and the rotary tables with them; autocast leaves both
    stored, the tables in the embedding's dtype, which a load stores like the projections."""
    stored = attention.q_proj.weight.dtype
    launches = set()
    for name, rotates, emits_values in _kernel_calls(attention):
        norm = getattr(attention, name)
        stored_weight = norm.weight.dtype if norm.with_scale else None
        for dtype in _compute_dtypes(stored):
            for weight_dtype, table_dtype in ((dtype, dtype), (stored_weight, stored)):
                launches.add(
                    HeadNormLaunch(
                        dtype,
                        weight_dtype if norm.with_scale else None,
                        table_dtype if rotates else None,
                        attention.head_dim,
                        emits_values,
                    )
                )
    return launches


def warm_gemma4_attention_kernels(model: nn.Module) -> None:
    """Compile the fused head-norm kernels each CUDA attention of ``model`` runs, forward and backward, with and without
    the norm weight's gradient, so neither a step nor a later freeze compiles one. Rank-local, no collective."""
    launches = set()
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention) and module.q_proj.weight.device.type == "cuda":
            device = module.q_proj.weight.device
            launches |= {(device, launch) for launch in _kernel_launches(module) if launch.dtype != torch.float64}
    for device, launch in sorted(launches, key=str):
        warm_head_norm_rotary_kernels(device, launch)


def apply_gemma4_patches() -> None:
    """Idempotent."""
    if not env_flag("HALO_GEMMA4_HEAD_NORM_ROTARY", True):
        return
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
