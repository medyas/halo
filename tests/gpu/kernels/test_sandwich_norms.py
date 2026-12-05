#!/usr/bin/env python
"""The fused sandwich-norm kernels against upstream's Gemma 4 MoE decoder layer over Halo's Liger norm (torch's fused
``F.rms_norm``), bit for bit: the layer's output, its input's gradient and every parameter's gradient at the release's
hidden width and realistic batch and length, frozen norms included; each probed stage seeing a wrong kernel; one binary
per kernel whatever the batch or length; and the warm-up's self-check passing every form on this GPU."""

from unittest.mock import patch

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from torch import nn
from transformers import Gemma4TextConfig

from halo.kernels import sandwich_norms
from halo.kernels.raw_bits import same_bits
from halo.kernels.sandwich_norms import warm_sandwich_norm_kernels
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families import gemma4
from halo.models.families.gemma4 import UPSTREAM_DECODER_FORWARD, apply_gemma4_patches
from tests.common.harness import gpu_test_main, record_check

# Gemma 4 26B-A4B's sliding layer (layer 0; the last must be global) at its hidden, head and expert widths, with 8 of its 128 experts: the experts' count
# changes no norm's arithmetic.
RELEASE_LAYER_CONFIG = {
    "vocab_size": 256,
    "hidden_size": 2816,
    "intermediate_size": 2112,
    "moe_intermediate_size": 704,
    "num_experts": 8,
    "top_k_experts": 2,
    "enable_moe_block": True,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 256,
    "sliding_window": 1024,
    "hidden_size_per_layer_input": 0,
    "num_kv_shared_layers": 0,
}
# Batch and length: the realistic 1k x1, 4k x1 and 1k x4, and two off every tile.
TOKEN_SHAPES = ((1, 1024), (1, 4096), (4, 1024), (1, 1), (3, 77))
_LIGER_SPEC = next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)
_KERNELS = (
    sandwich_norms._attention_residual_forward_kernel,
    sandwich_norms._attention_residual_backward_kernel,
    sandwich_norms._feed_forward_residual_forward_kernel,
    sandwich_norms._feed_forward_residual_backward_kernel,
)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def build_layer(dtype: torch.dtype = torch.bfloat16, seed: int = 0) -> gemma4_modeling.Gemma4TextDecoderLayer:
    """A release-width MoE decoder layer on Halo's Liger norm, every norm weight and scale off one, layer scalar 0.7."""
    config = Gemma4TextConfig(**RELEASE_LAYER_CONFIG, attn_implementation="eager", experts_implementation="grouped_mm")
    layer = gemma4_modeling.Gemma4TextDecoderLayer(config, layer_idx=0)
    apply_fused_modules_to_model(layer, _LIGER_SPEC, {"rms_norm": True})
    layer = layer.to(device="cuda", dtype=dtype).train()
    generator = _generator(seed)
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            noise = torch.randn(parameter.shape, device="cuda", generator=generator)
            scaled = "norm" in name or name.endswith("scale")
            parameter.copy_(1 + 0.1 * noise if scaled else 0.02 * noise)
        layer.layer_scalar.fill_(0.7)
    return layer


def layer_inputs(layer, batch: int, seq: int, distribution: str = "normal", seed: int = 1):
    """The layer's input and keyword arguments, and an output cotangent."""
    generator = _generator(seed)
    width = layer.hidden_size
    hidden = torch.randn(batch, seq, width, device="cuda", generator=generator)
    if distribution == "channel_scaled":
        hidden = hidden * 10 ** (0.5 * torch.randn(width, device="cuda", generator=generator))
    dtype = layer.post_attention_layernorm.weight.dtype
    positions = torch.arange(seq, device="cuda")[None].expand(batch, seq)
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(layer.config).cuda()
    cos, sin = rotary(hidden.to(dtype), positions, "sliding_attention")
    kwargs = {"position_embeddings": (cos, sin), "position_ids": positions, "shared_kv_states": {}}
    cotangent = (1e-3 * torch.randn(batch, seq, width, device="cuda", generator=generator)).to(dtype)
    if distribution == "zero_rows":
        # A padded tail: the last tokens' gradient all -0.0 or +0.0, which reaches every norm of those rows as zero.
        cotangent[:, -8::2], cotangent[:, -7::2] = -0.0, 0.0
    return (3 * hidden).to(dtype), kwargs, cotangent


def layer_step(layer, forward, hidden, kwargs, cotangent) -> list[torch.Tensor]:
    """The layer's output, then the gradients of its input and of every parameter that takes one."""
    layer.zero_grad(set_to_none=True)
    hidden = hidden.detach().clone().requires_grad_(True)
    out = forward(layer, hidden, **kwargs)
    out.backward(cotangent)
    return [out.detach(), hidden.grad, *(p.grad for p in layer.parameters() if p.requires_grad)]


def _labels(layer) -> list[str]:
    return ["output", "input gradient", *(name for name, p in layer.named_parameters() if p.requires_grad)]


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.element_size() == 2 else torch.int32)


def _differences(layer, got: list[torch.Tensor], want: list[torch.Tensor]) -> list[str]:
    assert len(got) == len(want), (len(got), len(want))
    findings = []
    for label, a, b in zip(_labels(layer), got, want, strict=True):
        if not same_bits(a, b):
            differ = _bits(a) != _bits(b)
            findings.append(
                f"{label}: {int(differ.sum())} of {a.numel()} differ, largest by "
                f"{(a.double() - b.double()).abs().max().item():.3e}"
            )
    return findings


def _counting_kernel_calls():
    calls = []
    real = gemma4.feed_forward_residual_norms
    return calls, patch.object(gemma4, "feed_forward_residual_norms", lambda *a, **k: calls.append(1) or real(*a, **k))


def _check_layer(layer, cases) -> None:
    failures = []
    for label, (hidden, kwargs, cotangent) in cases:
        want = layer_step(layer, UPSTREAM_DECODER_FORWARD, hidden, kwargs, cotangent)
        repeat = _differences(layer, layer_step(layer, UPSTREAM_DECODER_FORWARD, hidden, kwargs, cotangent), want)
        assert not repeat, f"{label}: upstream's own step is not reproducible, so no comparison holds: {repeat[:5]}"
        calls, counted = _counting_kernel_calls()
        with counted:
            got = layer_step(layer, gemma4_modeling.Gemma4TextDecoderLayer.forward, hidden, kwargs, cotangent)
        assert calls, f"{label}: the installed forward never reached the kernels"
        failures += [f"{label}: {finding}" for finding in _differences(layer, got, want)]
    assert not failures, "\n".join(failures[:40])


def test_the_layer_is_upstreams_bit_for_bit():
    layer = build_layer()
    _check_layer(layer, [(f"{b}x{s}", layer_inputs(layer, b, s)) for b, s in TOKEN_SHAPES])
    _check_layer(layer, [("channel_scaled 1x1024", layer_inputs(layer, 1, 1024, "channel_scaled"))])


def test_zero_rows_keep_torchs_signed_zeros():
    """A padded tail of -0.0 and +0.0 gradient rows gives torch's signed zeros, which value equality cannot tell
    apart, in bf16 and fp32; the self-check's probe, whose rows of zeros and of zero gradient hold the same, passes
    in bf16, fp16 and fp32."""
    for dtype in (torch.bfloat16, torch.float32):
        layer = build_layer(dtype)
        _check_layer(layer, [(f"zero_rows {dtype} 1x1024", layer_inputs(layer, 1, 1024, "zero_rows"))])
    layer = build_layer()
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert gemma4._sandwich_mismatch(layer, torch.device("cuda"), dtype) is None, dtype


def test_frozen_norms_are_upstreams_bit_for_bit():
    layer = build_layer()
    for name, parameter in layer.named_parameters():
        parameter.requires_grad_("layernorm" not in name)
    _check_layer(layer, [("frozen 1x1024", layer_inputs(layer, 1, 1024))])


def test_fp32_is_upstreams_bit_for_bit():
    layer = build_layer(torch.float32)
    _check_layer(layer, [("fp32 1x1024", layer_inputs(layer, 1, 1024))])


class _Altered:
    """A kernel launcher whose argument ``index`` passes through ``alter``."""

    def __init__(self, kernel, index: int, alter):
        self.kernel, self.index, self.alter = kernel, index, alter

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            args = list(args)
            args[self.index] = self.alter(args[self.index])
            return self.kernel[grid](*args, **kwargs)

        return launch


def test_a_wrong_kernel_fails():
    """The self-check and the layer comparison each see a dropped weight, a lost gradient and a skipped scalar."""
    wrong = (
        ("_attention_residual_forward_kernel", 4, torch.ones_like, "attention side output"),  # expert pre norm weight
        ("_attention_residual_backward_kernel", 1, torch.zeros_like, "attention side input gradient"),  # router's
        ("_feed_forward_residual_forward_kernel", 6, torch.ones_like, "feed-forward side output"),  # layer scalar
        ("_feed_forward_residual_backward_kernel", 6, torch.ones_like, "feed-forward side input gradient"),
    )
    layer = build_layer()
    hidden, kwargs, cotangent = layer_inputs(layer, 1, 1024)
    want = layer_step(layer, UPSTREAM_DECODER_FORWARD, hidden, kwargs, cotangent)
    for name, index, alter, stage in wrong:
        with patch.object(sandwich_norms, name, _Altered(getattr(sandwich_norms, name), index, alter)):
            assert gemma4._sandwich_mismatch(layer, torch.device("cuda"), torch.bfloat16) == stage, name
            got = layer_step(layer, gemma4_modeling.Gemma4TextDecoderLayer.forward, hidden, kwargs, cotangent)
            assert _differences(layer, got, want), name


def _compiled_binaries(kernel) -> int:
    caches = kernel.device_caches.get(torch.cuda.current_device())
    return len(caches[0]) if caches else 0


def test_the_warm_up_compiles_every_binary_a_step_runs():
    """No batch, length or frozen weight may select a binary the warm-up did not build, as an unseen one would stall
    one rank mid-step."""
    for kernel in _KERNELS:
        kernel.device_caches.clear()
    warm_sandwich_norm_kernels(torch.device("cuda"), torch.bfloat16, RELEASE_LAYER_CONFIG["hidden_size"])
    warm = [_compiled_binaries(kernel) for kernel in _KERNELS]
    assert all(warm), warm
    layer = build_layer()
    for frozen in (False, True):
        for name, parameter in layer.named_parameters():
            parameter.requires_grad_(not (frozen and "layernorm" in name))
        for batch, seq in TOKEN_SHAPES:
            layer_step(layer, gemma4_modeling.Gemma4TextDecoderLayer.forward, *layer_inputs(layer, batch, seq))
    assert [_compiled_binaries(kernel) for kernel in _KERNELS] == warm, "a shape compiled a new binary"


def test_the_self_check_passes_every_form_on_this_gpu():
    """The warm-up's probe finds every form upstream's bit for bit at the release's width, so no layer leaves the
    kernels: a false alarm would keep training exact but drop the kernels' speed."""
    for dtype in (torch.bfloat16, torch.float32):
        layers = nn.ModuleList([build_layer(dtype)])
        forms = gemma4._sandwich_forms(layers)
        assert forms, dtype
        for device, form_dtype, _width in forms:
            assert gemma4._sandwich_mismatch(layers[0], device, form_dtype) is None, form_dtype
        gemma4.warm_gemma4_sandwich_norm_kernels(layers)
        assert not hasattr(layers[0], gemma4._SANDWICH_MISMATCH_ATTR), getattr(
            layers[0], gemma4._SANDWICH_MISMATCH_ATTR
        )


@gpu_test_main(exact_world_size=1, prefix="sandwich_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    apply_gemma4_patches()
    record_check(checks, "the_layer_is_upstreams_bit_for_bit", test_the_layer_is_upstreams_bit_for_bit)
    record_check(checks, "zero_rows_keep_torchs_signed_zeros", test_zero_rows_keep_torchs_signed_zeros)
    record_check(checks, "frozen_norms_are_upstreams_bit_for_bit", test_frozen_norms_are_upstreams_bit_for_bit)
    record_check(checks, "fp32_is_upstreams_bit_for_bit", test_fp32_is_upstreams_bit_for_bit)
    record_check(checks, "a_wrong_kernel_fails", test_a_wrong_kernel_fails)
    record_check(
        checks, "the_warm_up_compiles_every_binary_a_step_runs", test_the_warm_up_compiles_every_binary_a_step_runs
    )
    record_check(
        checks, "the_self_check_passes_every_form_on_this_gpu", test_the_self_check_passes_every_form_on_this_gpu
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
