#!/usr/bin/env python
"""The softcapped cross-entropy against the stock head it replaces (the bf16 ``lm_head`` GEMM, upstream's ``/ 30``,
``tanh`` and ``* 30`` in bf16, ``ForCausalLMLoss`` through Liger's CE), bit for bit: the loss and the gradients of the
logits, the hidden states and the tied embedding at Gemma 4 26B-A4B's width and vocabulary, at 1k and 4k tokens under
completions-only masks; the self-check passing on this GPU, at the release vocabulary and at ones that end mid-block,
and failing a wrong kernel; and tiny Gemma 4 models with the softcapped head bound against their own forward."""

import torch
import torch.nn.functional as F
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.loss import loss_utils
from trl.trainer.utils import entropy_from_logits

from halo.kernels import softcapped_cross_entropy as kernel
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import bind_softcapped_head, patch_loss_utils_cross_entropy
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

HIDDEN, VOCAB, SOFTCAP = 2816, 262144, 30.0
# (batch, length): the 4k x1 and 1k x4 benchmark points and a 1k row.
SHAPES = ((1, 1024), (1, 4096), (4, 1024))


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _completion_labels(batch: int, length: int, vocab: int, seed: int) -> torch.Tensor:
    """Chat rows trained on completions only: each row masks a prompt of a third to two thirds of its length, then a
    second prompt turn inside the completion, and ends in masked padding."""
    generator = _generator(seed)
    labels = torch.randint(0, vocab, (batch, length), device="cuda", generator=generator)
    for row in range(batch):
        prompt = int(length * (0.33 + 0.33 * torch.rand((), device="cuda", generator=generator)))
        labels[row, :prompt] = LABEL_IGNORE_INDEX
        turn = prompt + (length - prompt) // 2
        labels[row, turn : turn + length // 16] = LABEL_IGNORE_INDEX
        labels[row, length - row * 37 - 5 :] = LABEL_IGNORE_INDEX
    return labels


def _stock_head(hidden, weight, labels, num_items=None):
    logits = F.linear(hidden, weight)
    logits.retain_grad()
    capped = logits / SOFTCAP
    capped = torch.tanh(capped)
    capped = capped * SOFTCAP
    loss = loss_utils.ForCausalLMLoss(capped, labels, VOCAB, num_items_in_batch=num_items)
    return loss, logits


def _softcapped_head(hidden, weight, labels, num_items=None):
    logits = F.linear(hidden, weight)
    logits.retain_grad()
    targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:].contiguous().view(-1)
    loss, _, _ = kernel.softcapped_cross_entropy(logits.view(-1, VOCAB), targets, SOFTCAP, num_items)
    return loss, logits


def _head_results(head, hidden, weight, labels, grad_scale, num_items) -> list[torch.Tensor]:
    """The loss and the gradients of the logits, the hidden states and the embedding, after a backward of
    ``grad_scale x loss``."""
    hidden, weight = hidden.detach().requires_grad_(), weight.detach().requires_grad_()
    loss, logits = head(hidden, weight, labels, num_items)
    (loss * grad_scale if grad_scale != 1.0 else loss).backward()
    results = [loss.detach(), logits.grad, hidden.grad, weight.grad]
    del logits
    return results


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view({2: torch.int16, 4: torch.int32}[tensor.element_size()])


def _assert_identical(got: list[torch.Tensor], want: list[torch.Tensor], names: tuple[str, ...]) -> None:
    """Raw bits, so a signed zero counts."""
    differing = [
        f"{name} ({int((_bits(a) != _bits(b)).sum())} elements)"
        for name, a, b in zip(names, got, want, strict=True)
        if a.dtype != b.dtype or not torch.equal(_bits(a), _bits(b))
    ]
    assert not differing, f"differs from the stock head: {', '.join(differing)}"


def test_the_release_head_is_the_stock_head_bit_for_bit():
    """Every benchmark shape under a mean, a 1k row also under a loss gradient off 1.0 and under a sum over a count."""
    weight = (torch.randn(VOCAB, HIDDEN, device="cuda", generator=_generator(0)) * 0.15).bfloat16()
    cases = [(batch, length, 1.0, None) for batch, length in SHAPES]
    cases += [(1, 1024, 0.37, None), (1, 1024, 1.0, torch.tensor(1500, device="cuda"))]
    for index, (batch, length, grad_scale, num_items) in enumerate(cases):
        generator = _generator(index + 1)
        # Channel-scaled hidden states, so some logits saturate the cap and most stay in its linear span.
        scale = torch.exp(0.5 * torch.randn(HIDDEN, device="cuda", generator=generator))
        hidden = (torch.randn(batch, length, HIDDEN, device="cuda", generator=generator) * scale).bfloat16()
        labels = _completion_labels(batch, length, VOCAB, seed=100 + index)
        want = _head_results(_stock_head, hidden, weight, labels, grad_scale, num_items)
        got = _head_results(_softcapped_head, hidden, weight, labels, grad_scale, num_items)
        _assert_identical(got, want, ("loss", "logits' gradient", "hidden gradient", "embedding gradient"))
        del want, got
        torch.cuda.empty_cache()


def test_the_self_check_passes_on_this_gpu():
    """The load-time probe (every finite bf16 value, each specialized supervised count, both reductions) at the
    release vocabulary and at vocabularies whose last block is partial: a false alarm would keep training exact but
    drop the head's speed."""
    for vocab in (VOCAB, 151936, 1000):
        mismatch = cross_entropy._softcapped_head_mismatch(torch.device("cuda"), vocab, SOFTCAP)
        assert mismatch is None, (vocab, mismatch)


def test_a_wrong_kernel_fails_the_self_check():
    """One gradient element one bf16 step off, or the loss one fp32 step off, is reported, each by name."""
    real = cross_entropy.softcapped_cross_entropy

    def gradient_off(logits, *args):
        def nudge(grad):
            grad = grad.clone()
            grad.view(torch.int16).view(-1)[7] += 1
            return grad

        logits.register_hook(nudge)
        return real(logits, *args)

    def loss_off(*args):
        loss, accuracy, entropy = real(*args)
        return loss + (torch.nextafter(loss, loss + 1) - loss).detach(), accuracy, entropy

    for wrong, expected in ((gradient_off, "gradient"), (loss_off, "loss")):
        cross_entropy.softcapped_cross_entropy = wrong
        try:
            mismatch = cross_entropy._softcapped_head_mismatch(torch.device("cuda"), 1000, SOFTCAP)
        finally:
            cross_entropy.softcapped_cross_entropy = real
        assert mismatch is not None and expected in mismatch, (expected, mismatch)


def _tiny_models():
    """A tiny Gemma 4 text model at the release head widths and the multimodal wrapper, each in bf16 with a softcap
    that bends its logits, as a stock copy and a copy carrying the softcapped head."""
    text_config = Gemma4TextConfig(
        **TINY_GEMMA4_WIDE_HEAD_CONFIG,
        layer_types=["sliding_attention", "full_attention"],
        attention_k_eq_v=True,
        final_logit_softcapping=3.0,
        attn_implementation="eager",
    )
    builders = {
        "Gemma4ForCausalLM": lambda: Gemma4ForCausalLM(text_config),
        "Gemma4ForConditionalGeneration": lambda: tiny_family_model(
            TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": 3.0}
        ),
    }
    for name, build in builders.items():
        torch.manual_seed(0)
        stock, bound = (build().to(device="cuda", dtype=torch.bfloat16).train() for _ in range(2))
        bound.load_state_dict(stock.state_dict())
        for model in (stock, bound):
            # Eager attention: mem-efficient SDPA sums its query gradient with atomics, which no run reproduces.
            model.set_attn_implementation("eager")
        assert bind_softcapped_head(bound), name
        yield name, stock, bound


def _compare_bound_model(name: str, stock, bound) -> None:
    vocab = stock.config.get_text_config().vocab_size
    ids = torch.randint(1, vocab, (2, 96), device="cuda", generator=_generator(7))
    labels = _completion_labels(2, 96, vocab, seed=8)
    want, got = stock(input_ids=ids, labels=labels), bound(input_ids=ids, labels=labels)
    assert got.logits is None, f"{name}: the softcapped head returned logits"
    want.loss.backward()
    got.loss.backward()
    grads = [(n, p.grad) for n, p in stock.named_parameters() if p.grad is not None]
    bound_grads = dict(bound.named_parameters())
    _assert_identical(
        [got.loss.detach(), *(bound_grads[n].grad for n, _ in grads)],
        [want.loss.detach(), *(g for _, g in grads)],
        ("loss", *(n for n, _ in grads)),
    )
    shift_logits, targets = want.logits[:, :-1].detach(), labels[:, 1:]
    supervised = targets != LABEL_IGNORE_INDEX
    hits = ((shift_logits.argmax(-1) == targets) & supervised).sum()
    _assert_identical([got.token_accuracy], [hits / supervised.sum()], (f"{name} token accuracy",))
    entropy = (entropy_from_logits(shift_logits.float()) * supervised).sum() / supervised.sum()
    torch.testing.assert_close(got.token_entropy, entropy, rtol=1e-4, atol=1e-4, msg=name)

    with torch.no_grad():
        for training, forward_labels in ((False, labels), (True, None)):
            stock.train(training)
            bound.train(training)
            want_logits = stock(input_ids=ids, labels=forward_labels).logits
            got_logits = bound(input_ids=ids, labels=forward_labels).logits
            _assert_identical([got_logits], [want_logits], (f"{name} logits (training={training})",))


def test_a_bound_model_is_its_own_forward_bit_for_bit():
    """A training forward with labels: the loss and every parameter gradient, the tied embedding's included, equal
    the model's own; the accuracy equals SFT's argmax count off the logits and the entropy TRL's within rounding. An
    eval forward and a forward without labels return the model's own logits. Deterministic algorithms keep the
    experts' scatter from reordering its sums between the two models."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        for name, stock, bound in _tiny_models():
            _compare_bound_model(name, stock, bound)
    finally:
        torch.use_deterministic_algorithms(False)


@gpu_test_main(exact_world_size=1, prefix="softcapped_cross_entropy", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    patch_loss_utils_cross_entropy()
    record_check(checks, "the_self_check_passes_on_this_gpu", test_the_self_check_passes_on_this_gpu)
    record_check(
        checks, "the_release_head_is_the_stock_head_bit_for_bit", test_the_release_head_is_the_stock_head_bit_for_bit
    )
    record_check(checks, "a_wrong_kernel_fails_the_self_check", test_a_wrong_kernel_fails_the_self_check)
    record_check(
        checks, "a_bound_model_is_its_own_forward_bit_for_bit", test_a_bound_model_is_its_own_forward_bit_for_bit
    )
    return {"checks": checks, "metrics": {}}


if __name__ == "__main__":
    run()
