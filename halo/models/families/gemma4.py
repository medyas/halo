"""Gemma 4's text attention with its per-head q/k/v RMSNorms and rotary on the fused kernels: each projection is read once
and written head-major, where upstream runs some twenty unfused kernels per layer. An input off CUDA or in fp64 runs
upstream's own forward; ``HALO_GEMMA4_HEAD_NORM_ROTARY=0`` leaves upstream's class as it is."""

import functools
import logging

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.head_norm_rotary import (
    head_rms_norm_rotary,
    key_value_rms_norm_rotary,
    warm_head_norm_rotary_kernels,
)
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


def _weight(norm: nn.Module) -> torch.Tensor | None:
    return norm.weight if norm.with_scale else None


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
    """fp32 storage computes in bf16 under autocast or an FSDP2 mixed-precision policy, so both get compiled."""
    return (stored, torch.bfloat16) if stored == torch.float32 else (stored,)


def _attention_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, torch.dtype, int]]:
    """``(device, activation dtype, norm weight dtype, head_dim)`` each attention of ``model`` may run its kernels at."""
    layouts = set()
    for module in model.modules():
        if isinstance(module, gemma4_modeling.Gemma4TextAttention):
            device = module.q_proj.weight.device
            for dtype in _compute_dtypes(module.q_proj.weight.dtype):
                for norm_dtype in _compute_dtypes(module.q_norm.weight.dtype):
                    layouts.add((device, dtype, norm_dtype, module.head_dim))
    return layouts


def warm_gemma4_attention_kernels(model: nn.Module) -> None:
    """Compile the fused head-norm kernels each CUDA attention of ``model`` runs, forward and backward, with and without
    the norm weight's gradient, so neither a step nor a later freeze compiles one. Rank-local, no collective."""
    for device, dtype, norm_dtype, head_dim in sorted(_attention_layouts(model), key=str):
        if device.type == "cuda" and dtype != torch.float64:
            for weight_grad in (True, False):
                warm_head_norm_rotary_kernels(device, dtype, norm_dtype, head_dim, weight_grad=weight_grad)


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
        on_kernels = hidden_states.is_cuda and hidden_states.dtype != torch.float64
        return (_fused_attention_forward if on_kernels else stock)(self, hidden_states, *args, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(attention, forward)
    register_kernel_warmup(warm_gemma4_attention_kernels)
    if is_global_main_process():
        logger.info("Patched Gemma4TextAttention.forward onto the fused head-norm rotary kernels")
