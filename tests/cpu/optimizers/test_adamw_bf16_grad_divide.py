#!/usr/bin/env python
"""A single EP group's expert-gradient divide, taken inside AdamWBF16's step: the update matches divide-then-step bit
for bit, the clip's global norm keeps the divided grads' bits for a power-of-two divisor (any other divides in place),
and the divide applies to one step only."""

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism import grad_clipping
from tests.common.equivalence.tensor_records import bitwise_equal
from tests.common.repo import probe_findings
from tests.common.single_group_ep_trainer import InPlaceDivideAdamWBF16, SingleGroupEPTrainer

MAX_NORM = 0.5
# Far above any norm here: the clip hands over a coefficient of exactly 1.
NO_CLIP = 1e9
# The indices of _base's params whose gradients take the divide.
DIVIDED = (0, 2)
_MARKER = "GRAD_DIVISOR_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.adamw_bf16_reference import grad_divisor_mismatches
print({_MARKER!r} + "|".join(grad_divisor_mismatches("cpu")))
"""


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _base(seed: int = 0) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """A divided bf16 param, an undivided bf16 one and a divided fp32 one, with grads well past ``MAX_NORM``."""
    generator = torch.Generator().manual_seed(seed)
    shapes = [((33, 65), torch.bfloat16), ((17,), torch.bfloat16), ((9, 7), torch.float32)]
    weights = [torch.randn(shape, generator=generator).to(dtype) for shape, dtype in shapes]
    grads = [(torch.randn(shape, generator=generator) * 3).to(dtype) for shape, dtype in shapes]
    return weights, grads


def _assert_states_equal(got: AdamWBF16, want: AdamWBF16) -> None:
    for p, ref in zip(got.param_groups[0]["params"], want.param_groups[0]["params"], strict=True):
        assert bitwise_equal(p.detach(), ref.detach()), "the weight differs from divide-then-step"
        for key in ("exp_avg", "exp_avg_sq"):
            assert bitwise_equal(got.state[p][key], want.state[ref][key]), f"{key} differs from divide-then-step"


@pytest.mark.parametrize("divisor", (3, 2), ids=("inexact_in_bf16", "power_of_two"))
@pytest.mark.parametrize("scale", (None, 0.3), ids=("no_clip", "clip"))
@pytest.mark.parametrize("skip", (None, False, True), ids=("no_guard", "guard_applies", "guard_skips"))
def test_eager_step_divides_as_div_then_steps(divisor, scale, skip):
    """The eager bf16 path and the fp32 path. 3 is inexact in bf16, where one merged multiply would round
    differently; 0.3 is an inexact clip scale. A skipping guard skips the middle step, so state exists to compare."""
    weights, grads = _base()
    optimizers = []
    for deferred in (False, True):
        params = [nn.Parameter(w.clone()) for w in weights]
        optimizer = AdamWBF16(_named(params), lr=1e-2, weight_decay=0.1, use_triton=False)
        for step in range(3):
            skips = bool(skip) and step == 1
            for i, (p, g) in enumerate(zip(params, grads, strict=True)):
                p.grad = g.clone()
                if i in DIVIDED and not deferred:
                    p.grad.div_(divisor)
            if deferred:
                optimizer.defer_grad_divide([params[i] for i in DIVIDED], divisor)
            if scale is not None:
                optimizer.defer_grad_scale(torch.tensor(scale))
            if skip is not None:
                optimizer.skip_next_step_if(torch.tensor(skips))
            optimizer.step()
            if skip is not None:
                optimizer.settle_step(skips)
            if deferred:
                assert all(bitwise_equal(p.grad, g) for p, g in zip(params, grads, strict=True)), (
                    "the step wrote its divide into the gradients"
                )
        optimizers.append(optimizer)
    _assert_states_equal(optimizers[1], optimizers[0])


def test_fused_kernel_divides_as_cuda_div_then_steps_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


def test_a_deferred_divide_reaches_one_step_and_zero_grad_drops_it():
    weights, grads = _base()
    params = [nn.Parameter(w.clone()) for w in weights]
    reference = [nn.Parameter(w.clone()) for w in weights]
    optimizer = AdamWBF16(_named(params), lr=1e-2, use_triton=False)
    plain = AdamWBF16(_named(reference), lr=1e-2, use_triton=False)

    def step(divide: bool, discard: bool = False) -> None:
        for p, ref, g in zip(params, reference, grads, strict=True):
            p.grad, ref.grad = g.clone(), g.clone()
        if divide:
            optimizer.defer_grad_divide(params, 4)
            if discard:
                optimizer.zero_grad()
                for p, g in zip(params, grads, strict=True):
                    p.grad = g.clone()
            else:
                for ref in reference:
                    ref.grad.div_(4)
        optimizer.step()
        plain.step()
        _assert_states_equal(optimizer, plain)

    step(divide=True)
    step(divide=False)  # A divide that reached a second step would move the moments.
    step(divide=True, discard=True)


def test_a_divide_the_optimizer_cannot_apply_is_refused():
    params = [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(2)]
    optimizer = AdamWBF16(_named(params[:1]), lr=1e-2)
    with pytest.raises(ValueError, match="1 parameter\\(s\\) this AdamWBF16 does not step"):
        optimizer.defer_grad_divide(params, 2)
    for divisor in (0, 2.0, True):
        with pytest.raises(ValueError, match="positive integer divisor"):
            optimizer.defer_grad_divide(params[:1], divisor)


class _Model(nn.Module):
    def __init__(self, weights: list[torch.Tensor]):
        super().__init__()
        self.expert_bank, self.router, self.expert_fp32 = (nn.Parameter(w.clone()) for w in weights)


def _trainer(weights: list[torch.Tensor], divisor: int, optimizer_cls) -> SingleGroupEPTrainer:
    model = _Model(weights)
    trainer = SingleGroupEPTrainer(model, [model.expert_bank, model.expert_fp32], [model.router], divisor)
    trainer.optimizer = optimizer_cls(list(model.named_parameters()), lr=1e-2, weight_decay=0.1, use_triton=False)
    return trainer


@pytest.mark.parametrize("divisor", (2, 4, 3), ids=("ep2", "ep4", "ep3"))
@pytest.mark.parametrize("max_norm", (MAX_NORM, NO_CLIP, 0.0), ids=("clips", "under_the_norm", "clip_off"))
def test_the_ep_clip_and_step_match_the_in_place_divide(divisor, max_norm, monkeypatch):
    """The production clip and sweep, against the same trainer whose optimizer has no deferred divide: the norm, and
    the weights and moments after three steps, keep their bits. A power of two defers the divide; 3, whose squared
    norm would not divide out exactly, divides in place."""
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))  # cuda on a GPU host
    weights, grads = _base(seed=1)
    trainers, norms = [], []
    for optimizer_cls in (InPlaceDivideAdamWBF16, AdamWBF16):
        trainer = _trainer(weights, divisor, optimizer_cls)
        params = list(trainer.model.parameters())
        for step in range(3):
            trainer.state.global_step = step
            for p, g in zip(params, grads, strict=True):
                p.grad = g.clone()
            norms.append(trainer.accelerator.clip_grad_norm_(params, max_norm))
            if optimizer_cls is AdamWBF16:
                deferring = divisor & (divisor - 1) == 0
                kept = all(bitwise_equal(p.grad, g) for p, g in zip(params, grads, strict=True))
                assert kept == deferring, f"divisor {divisor}: the sweep deferred {kept}, expected {deferring}"
                assert bool(trainer.optimizer._grad_divisors) == deferring
            trainer.optimizer.step()
        trainers.append(trainer)
    in_place, deferred = norms[:3], norms[3:]
    assert all(bitwise_equal(a, b) for a, b in zip(in_place, deferred, strict=True)), (in_place, deferred)
    undivided = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))
    assert (deferred[0] - undivided).abs() > 1e-3 * undivided, "premise: the divide moves the norm"
    _assert_states_equal(trainers[1].optimizer, trainers[0].optimizer)


def test_an_optimizer_without_the_hook_still_gets_divided_gradients(monkeypatch):
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))
    weights, grads = _base(seed=2)
    trainer = _trainer(weights, 2, InPlaceDivideAdamWBF16)
    params = list(trainer.model.parameters())
    for p, g in zip(params, grads, strict=True):
        p.grad = g.clone()
    trainer.accelerator.clip_grad_norm_(params, NO_CLIP)
    for i, (p, g) in enumerate(zip(params, grads, strict=True)):
        assert bitwise_equal(p.grad, g / 2 if i in DIVIDED else g)
    assert not trainer.optimizer._grad_divisors


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
