#!/usr/bin/env python
"""Every binary a training step selects from Gemma 4's fused kernels (the head norm and rotary, the sandwich norms, the
softcapped head and matmul attention's score softmax), whatever its batch, length, layouts or supervised count, is one
the load-time warm-up or self-check already built, by Triton's keying rules: no step compiles one. A batch-1 row's
shifted targets, eight bytes past an aligned start, are the case a probe of aligned targets missed. The GPU suite counts
the compiled binaries themselves."""

import contextlib
from types import MethodType
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.kernels import head_norm_rotary as hnr
from halo.kernels import sandwich_norms as sn
from halo.kernels import score_softmax
from halo.kernels import softcapped_cross_entropy as ce
from halo.kernels.head_norm_rotary import (
    head_rms_norm_rotary,
    key_value_rms_norm_rotary,
    warm_head_norm_rotary_kernels,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sandwich_norms import (
    attention_residual_norms,
    feed_forward_residual_norms,
    warm_sandwich_norm_kernels,
)
from halo.model_loading.liger import cross_entropy
from halo.models.attention import sdpa_flex_sliding
from halo.models.families import gemma4
from halo.models.introspection.module_tree import hidden_state_backbone
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.triton_binaries import RecordingKernel

_CPU = torch.device("cpu")
_BF16 = torch.bfloat16
# Gemma 4 26B-A4B's attention: 16 query heads; sliding layers 8 key-value heads of 256, global layers 2 of 512 with
# keys reused as values.
_RELEASE_ATTENTION = {
    "hidden_size": 64,
    "head_dim": 256,
    "global_head_dim": 512,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_global_key_value_heads": 2,
    "attention_k_eq_v": True,
    "num_hidden_layers": 2,
    "layer_types": ["sliding_attention", "full_attention"],
    "hidden_size_per_layer_input": 0,
    "num_kv_shared_layers": 0,
}
_RELEASE_WIDTH = 2816
_SOFTCAP = 30.0


@contextlib.contextmanager
def _recording(module, *names: str):
    """``module``'s kernels ``names`` recording the binaries their launches select."""
    recorders = [RecordingKernel(getattr(module, name)) for name in names]
    with contextlib.ExitStack() as stack:
        for name, recorder in zip(names, recorders, strict=True):
            stack.enter_context(patch.object(module, name, recorder))
        yield recorders


def _selected(recorders: list[RecordingKernel]) -> set[tuple]:
    selected = set().union(*(recorder.binaries for recorder in recorders))
    for recorder in recorders:
        recorder.binaries.clear()
    return selected


def _zeros_like_weight(normed_grad, x, rstd, weight, width):
    return torch.zeros_like(weight)


def _fused_rms_norm_backward(grad, x, shape, rstd, weight, mask):
    return torch.zeros_like(x), torch.zeros_like(weight) if mask[1] else None


@pytest.fixture
def torch_weight_grads(monkeypatch):
    """torch's own weight-gradient kernels, which are not Triton's, as stand-ins."""
    for module in (hnr, sn):
        monkeypatch.setattr(module, "rms_norm_weight_grad", _zeros_like_weight)
        monkeypatch.setattr(module, "warm_rms_norm_weight_grad", lambda *args: None)
    monkeypatch.setattr(torch.ops.aten, "_fused_rms_norm_backward", _fused_rms_norm_backward)


def _release_launches():
    """Every head-norm form the warm-up plans for Gemma 4 26B-A4B's attention layers in bf16."""
    model = Gemma4ForCausalLM(Gemma4TextConfig(**_RELEASE_ATTENTION, vocab_size=64)).to(_BF16)
    attentions = [layer.self_attn for layer in model.model.layers]
    return sorted(
        {launch for attention in attentions for _name, launch in gemma4._named_kernel_launches(attention)}, key=str
    )


# Gemma 4 26B-A4B's kernel calls: (head width, heads, the call) for each norm of its sliding and global layers.
_RELEASE_CALLS = (
    (256, 16, "query"),
    (256, 8, "key"),
    (256, 8, "value"),
    (512, 16, "query"),
    (512, 2, "keys as values"),
)


def _head_norm_outputs(call: str, x, head_dim: int, weight, cos) -> tuple[torch.Tensor, ...]:
    if call == "value":
        return (head_rms_norm_rotary(x, head_dim, 1e-6),)
    if call == "keys as values":
        return key_value_rms_norm_rotary(x, head_dim, 1e-6, weight, cos, cos, 1e-6)
    return (head_rms_norm_rotary(x, head_dim, 1e-6, weight, cos, cos),)


def _head_norm_steps(head_dims: tuple[int, ...]) -> None:
    """Gemma 4's kernel calls at ``head_dims``: batch and length on and off the tiles, rotary tables shared across a
    batch, frozen weights, and the cotangent layouts SDPA's (head-strided) and FlexAttention's padded rows (a slice of
    a longer row) hand back."""
    for head_dim, heads, call in _RELEASE_CALLS:
        if head_dim not in head_dims:
            continue
        for batch, seq in ((1, 1000), (2, 77), (1, 1)):
            x = torch.randn(batch, seq, heads * head_dim, dtype=_BF16, requires_grad=True)
            cos = torch.randn(1, seq, head_dim, dtype=_BF16)
            for frozen in (False, True):
                weight = torch.ones(head_dim, dtype=_BF16, requires_grad=not frozen)
                outputs = _head_norm_outputs(call, x, head_dim, weight, cos)
                shape = (batch, heads, seq, head_dim)
                strided = torch.randn(batch, seq, heads, head_dim, dtype=_BF16).transpose(1, 2)
                padded = torch.randn(batch, heads, seq + 3, head_dim, dtype=_BF16)[:, :, :seq]
                for cotangent in (torch.ones(shape, dtype=_BF16), strided, padded):
                    torch.autograd.grad(outputs, x, [cotangent] * len(outputs), retain_graph=True)


@pytest.mark.usefixtures("torch_weight_grads")
def test_a_head_norm_step_selects_only_warmed_binaries():
    with _recording(hnr, "_forward_kernel", "_backward_kernel") as recorders:
        for launch in _release_launches():
            warm_head_norm_rotary_kernels(_CPU, launch)
        warmed = _selected(recorders)
        _head_norm_steps((256, 512))
        unwarmed = _selected(recorders) - warmed
    assert not unwarmed, unwarmed


@pytest.mark.usefixtures("torch_weight_grads")
def test_a_head_width_left_out_of_the_warm_up_is_seen():
    """The negative control: a warm-up of the sliding forms alone misses the global layers' binaries."""
    with _recording(hnr, "_forward_kernel", "_backward_kernel") as recorders:
        for launch in _release_launches():
            if launch.head_dim == 256:
                warm_head_norm_rotary_kernels(_CPU, launch)
        warmed = _selected(recorders)
        _head_norm_steps((512,))
        assert _selected(recorders) - warmed


@pytest.mark.usefixtures("torch_weight_grads")
def test_a_sandwich_step_selects_only_warmed_binaries():
    """Rows on and off every tile, an attention output eight bytes past an aligned start (which the launcher copies
    onto the alignment the binary assumes) and frozen weights."""
    kernels = (
        "_attention_residual_forward_kernel",
        "_attention_residual_backward_kernel",
        "_feed_forward_residual_forward_kernel",
        "_feed_forward_residual_backward_kernel",
    )
    with _recording(sn, *kernels) as recorders:
        warm_sandwich_norm_kernels(_CPU, _BF16, _RELEASE_WIDTH)
        warmed = _selected(recorders)
        for batch, seq in ((1, 1000), (2, 77), (1, 1)):
            rows, shape = batch * seq, (batch, seq, _RELEASE_WIDTH)
            offset = torch.randn(rows * _RELEASE_WIDTH + 4, dtype=_BF16)[4:].view(shape).requires_grad_()
            residual = torch.randn(shape, dtype=_BF16, requires_grad=True)
            for frozen in (False, True):
                weights = tuple(torch.ones(_RELEASE_WIDTH, dtype=_BF16, requires_grad=not frozen) for _ in range(3))
                outputs = attention_residual_norms(offset, residual, weights, (1e-6,) * 3)
                torch.autograd.grad(outputs, (offset, residual), [torch.ones_like(out) for out in outputs])
                experts = torch.randn(rows, _RELEASE_WIDTH, dtype=_BF16, requires_grad=True)
                out = feed_forward_residual_norms(
                    residual, experts.view(shape), residual, weights, (1e-6,) * 3, torch.ones(1, dtype=_BF16)
                )
                torch.autograd.grad(out, (residual, experts), torch.ones_like(out))
        unwarmed = _selected(recorders) - warmed
    assert not unwarmed, unwarmed


def _completion_labels(batch: int, seq: int, vocab: int, supervised: int | None = None) -> torch.Tensor:
    """Each row masks a prompt and trains on the rest, or on its last ``supervised`` targets."""
    labels = torch.randint(0, vocab, (batch, seq))
    labels[:, : seq // 3 if supervised is None else seq - supervised] = LABEL_IGNORE_INDEX
    return labels


def _cpu_softcapped_input(logits: torch.Tensor) -> bool:
    return logits.dtype == _BF16 and logits.dim() == 2 and logits.stride(1) == 1


def test_a_softcapped_head_step_selects_only_probed_binaries(monkeypatch):
    """The bound head of a tiny Gemma 4 scores its own shifted labels: batch 1 (targets eight bytes past an aligned
    start) and 2, a mean and a sum, and supervised counts of one, 16 and any other, against the binaries the load-time
    probe built."""
    config = Gemma4TextConfig(
        **TINY_GEMMA4_WIDE_HEAD_CONFIG,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=_SOFTCAP,
        attn_implementation="eager",
    )
    model = Gemma4ForCausalLM(config).to(_BF16).train()
    vocab = config.vocab_size
    monkeypatch.setattr(cross_entropy, "is_softcapped_cross_entropy_input", _cpu_softcapped_input)
    with _recording(ce, "_softcapped_ce_forward_kernel", "_softcapped_ce_backward_kernel") as recorders:
        with patch.object(cross_entropy, "_same_bits", lambda a, b: True):
            assert cross_entropy._softcapped_head_mismatch(_CPU, vocab, _SOFTCAP) is None
        probed = _selected(recorders)
        head = cross_entropy._softcapped_head_forward(type(model).forward, hidden_state_backbone(model), _SOFTCAP)
        model.forward = MethodType(head, model)
        for batch, seq, supervised in ((1, 50, None), (2, 40, None), (1, 50, 16), (1, 50, 1)):
            for num_items in (None, torch.tensor(7)):
                ids = torch.randint(0, vocab, (batch, seq))
                labels = _completion_labels(batch, seq, vocab, supervised)
                model(input_ids=ids, labels=labels, num_items_in_batch=num_items).loss.backward()
        unprobed = _selected(recorders) - probed
    assert not unprobed, unprobed


def _fused_whenever_supported(q, weights_dtype, kv_len, scaling):
    return score_softmax.supports_score_softmax(kv_len)


def test_a_matmul_attention_step_selects_only_probed_binaries(monkeypatch):
    """Global layers through matmul attention at key counts reaching every kernel form, causal and padded, against
    the binaries the load-time probe built at Gemma 4's scale."""
    monkeypatch.setattr(sdpa_flex_sliding, "_fuses_global_softmax", _fused_whenever_supported)
    with _recording(score_softmax, "_softmax_forward_kernel", "_softmax_backward_kernel") as recorders:
        with patch.object(score_softmax, "_same_bits", lambda a, b: True):
            assert score_softmax.find_score_softmax_mismatch(_CPU, 1.0) is None
        probed = _selected(recorders)
        for seq in (40, 1100, 2100):
            query = torch.randn(1, 4, seq, 64, dtype=_BF16, requires_grad=True)
            key, value = (torch.randn(1, 2, seq, 64, dtype=_BF16, requires_grad=True) for _ in range(2))
            padded = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
            padded[..., seq - 5 :] = False
            for mask, causal in ((None, True), (padded, False)):
                out = sdpa_flex_sliding._matmul_global_attention(query, key, value, mask, 1.0, causal)
                torch.autograd.grad(out, (query, key, value), torch.ones_like(out))
        unprobed = _selected(recorders) - probed
    assert not unprobed, unprobed


def test_shifted_batch_one_targets_sit_off_the_alignment():
    """The premise of the softcapped head's unkeyed targets: the bound head's shift of a batch-1 row is a view eight
    bytes into its padded labels, which ``contiguous`` keeps, while a longer batch copies."""
    for batch, offset in ((1, 8), (2, 0)):
        labels = torch.zeros(batch, 64, dtype=torch.long)
        targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous().view(-1)
        assert targets.data_ptr() % 16 == offset, batch


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
