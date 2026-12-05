#!/usr/bin/env python
"""The softcapped head's routing and guards: which forwards it scores and which it leaves to the model, the stock
fallback, the refusals at bind time, and the dispatch conditions that bind it. The kernel is Triton-only, so a torch
stand-in computing the stock chain takes its place; its bitwise contract is pinned on GPU."""

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, Qwen3Config, Qwen3ForCausalLM
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy, dispatch
from halo.model_loading.liger.cross_entropy import bind_softcapped_head
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG, TINY_QWEN3_CONFIG

SOFTCAP = 3.0


def _stand_in(calls: list):
    """The stock chain the kernel reproduces, recording each call: ``(loss, accuracy, entropy)`` with a sentinel
    entropy."""

    def softcapped_cross_entropy(logits, targets, softcap, num_items_in_batch=None):
        calls.append(num_items_in_batch)
        capped = torch.tanh(logits / softcap) * softcap
        loss = loss_utils.ForCausalLMLoss(
            capped[None], None, logits.shape[-1], num_items_in_batch=num_items_in_batch, shift_labels=targets[None]
        )
        return loss, torch.tensor(0.25), torch.tensor(7.0)

    return softcapped_cross_entropy


def _gemma4(**overrides) -> Gemma4ForCausalLM:
    torch.manual_seed(0)
    config = Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "layer_types": ["sliding_attention", "full_attention"],
            "final_logit_softcapping": SOFTCAP,
            "attn_implementation": "eager",
            **overrides,
        }
    )
    return Gemma4ForCausalLM(config).train()


@pytest.fixture
def kernel_calls(monkeypatch) -> list:
    """A CUDA host whose probe passes, with the stand-in kernel taking every input."""
    calls: list = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cross_entropy, "_softcapped_head_mismatch", lambda *args: None)
    monkeypatch.setattr(cross_entropy, "softcapped_cross_entropy", _stand_in(calls))
    monkeypatch.setattr(cross_entropy, "is_softcapped_cross_entropy_input", lambda logits: True)
    return calls


def _batch(vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(1, vocab, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :4] = LABEL_IGNORE_INDEX
    return input_ids, labels


def test_a_training_forward_with_labels_scores_through_the_kernel(kernel_calls):
    model = _gemma4()
    input_ids, labels = _batch(model.config.vocab_size)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        assert bind_softcapped_head(model)
        bound = model(input_ids=input_ids, labels=labels)
        counted = model(input_ids=input_ids, labels=labels, num_items_in_batch=torch.tensor(5))
    assert kernel_calls == [None, torch.tensor(5)]
    assert bound.logits is None
    assert torch.equal(bound.loss, native.loss)
    assert bound.token_accuracy == 0.25 and bound.token_entropy == 7.0
    # The kernel scores the hidden states the backbone returned, at every position the labels cover.
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous()
    native_sum = loss_utils.ForCausalLMLoss(
        native.logits, None, model.config.vocab_size, num_items_in_batch=torch.tensor(5), shift_labels=shift_labels
    )
    assert torch.equal(counted.loss, native_sum)


def test_shift_labels_score_in_place_of_labels(kernel_calls):
    model = _gemma4()
    input_ids, labels = _batch(model.config.vocab_size)
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous()
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        assert bind_softcapped_head(model)
        bound = model(input_ids=input_ids, shift_labels=shift_labels)
    assert bound.logits is None and torch.equal(bound.loss, native.loss)


@pytest.mark.parametrize(
    ("training", "kwargs"),
    [
        (False, {"labels": True}),
        (True, {}),
        (True, {"labels": True, "skip_logits": False}),
        (True, {"shift_labels": True, "logits_to_keep": 3}),
    ],
    ids=["eval", "no_labels", "skip_logits_false", "logits_to_keep"],
)
def test_any_other_forward_is_the_models_own(kernel_calls, training, kwargs):
    model = _gemma4()
    input_ids, labels = _batch(model.config.vocab_size)
    if kwargs.pop("labels", False):
        kwargs["labels"] = labels
    if kwargs.pop("shift_labels", False):
        kwargs["shift_labels"] = labels[:, -3:].contiguous()
    model.train(training)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, **kwargs)
        assert bind_softcapped_head(model)
        bound = model(input_ids=input_ids, **kwargs)
    assert not kernel_calls
    assert torch.equal(bound.logits, native.logits)
    assert (bound.loss is None) == (native.loss is None)
    if native.loss is not None:
        assert torch.equal(bound.loss, native.loss)


def test_skip_logits_without_labels_raises(kernel_calls):
    model = _gemma4()
    assert bind_softcapped_head(model)
    with pytest.raises(ValueError, match="skip_logits is True"):
        model(input_ids=_batch(model.config.vocab_size)[0], skip_logits=True)


def test_logits_the_kernel_does_not_take_go_through_the_stock_head(kernel_calls, monkeypatch):
    monkeypatch.setattr(cross_entropy, "is_softcapped_cross_entropy_input", lambda logits: False)
    model = _gemma4()
    input_ids, labels = _batch(model.config.vocab_size)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        assert bind_softcapped_head(model)
        bound = model(input_ids=input_ids, labels=labels)
    assert not kernel_calls
    assert torch.equal(bound.logits, native.logits) and torch.equal(bound.loss, native.loss)


def test_the_bound_forward_advertises_skip_logits(kernel_calls):
    model = _gemma4()
    assert bind_softcapped_head(model)
    assert "skip_logits" in model.forward.__signature__.parameters


def test_a_failed_probe_keeps_the_models_own_head(kernel_calls, monkeypatch, caplog):
    monkeypatch.setattr(cross_entropy, "_softcapped_head_mismatch", lambda *args: "the loss, under a mean")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "a test GPU")
    model = _gemma4()
    own = model.forward
    assert not bind_softcapped_head(model)
    assert model.forward == own
    assert "differs from Gemma4ForCausalLM's own head on a test GPU in the loss" in caplog.text


def test_no_cuda_binds_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = _gemma4()
    own = model.forward
    assert not bind_softcapped_head(model)
    assert model.forward == own


def test_rocm_binds_nothing(kernel_calls, monkeypatch):
    """The kernels' tanh is inline PTX."""
    monkeypatch.setattr(torch.version, "hip", "6.4")
    model = _gemma4()
    own = model.forward
    assert not bind_softcapped_head(model)
    assert model.forward == own


def test_a_head_without_a_softcap_is_refused(kernel_calls):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    with pytest.raises(ValueError, match="only softcaps its logits"):
        bind_softcapped_head(model)


def test_a_head_off_the_loss_vocabulary_is_refused(kernel_calls):
    model = _gemma4()
    model.lm_head = torch.nn.Linear(model.config.hidden_size, model.config.vocab_size + 8, bias=False)
    with pytest.raises(ValueError, match="output embedding has"):
        bind_softcapped_head(model)


def _gemma4_spec():
    return next(spec for spec in LIGER_FAMILY_SPECS if "gemma4_text" in spec.model_types)


@pytest.mark.parametrize(
    ("applied", "env", "serves"),
    [
        ({"cross_entropy": True}, None, True),
        ({"cross_entropy": True}, "0", False),
        ({"cross_entropy": False}, None, False),
        ({}, None, False),
    ],
)
def test_dispatch_serves_the_head_under_the_scoped_cross_entropy_and_the_switch(monkeypatch, applied, env, serves):
    if env is None:
        monkeypatch.delenv("HALO_SOFTCAPPED_HEAD", raising=False)
    else:
        monkeypatch.setenv("HALO_SOFTCAPPED_HEAD", env)
    config = _gemma4().config
    setattr(config, dispatch.LIGER_APPLIED_CONFIG_ATTR, applied)
    assert dispatch._serves_softcapped_head(config) is serves


def test_only_a_family_declaring_the_head_is_served(monkeypatch):
    monkeypatch.delenv("HALO_SOFTCAPPED_HEAD", raising=False)
    config = Qwen3Config(**TINY_QWEN3_CONFIG)
    setattr(config, dispatch.LIGER_APPLIED_CONFIG_ATTR, {"cross_entropy": True})
    assert _gemma4_spec().softcapped_head
    assert not dispatch._serves_softcapped_head(config)
    assert [spec.model_types for spec in LIGER_FAMILY_SPECS if spec.softcapped_head] == [("gemma4_text",)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
