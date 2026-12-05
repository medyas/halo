#!/usr/bin/env python
"""A single EP group's expert-gradient divide folded into AdamWBF16's step, run through the production EP clip and
sweep against the in-place divide: plain expert banks, a plain router and DTensor shards keep the raw bits of every
weight, moment and clip norm over four steps (one of them skipped as non-finite), at one tensor per launch and at
sm_100/103's 256."""

import contextlib

import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.dtensor import to_local
from tests.common.equivalence.tensor_records import bitwise_equal
from tests.common.harness import gpu_test_main, record_check
from tests.common.single_group_ep_trainer import InPlaceDivideAdamWBF16, SingleGroupEPTrainer

# Far above any norm here: the clip hands the step a coefficient of exactly 1.
NO_CLIP = 1e9
STEPS = 4
NON_FINITE_STEP = 2
# Expert-bank shapes (local experts, rows, columns), Gemma 4's gate_up / down layout at a reduced width, plus a bank
# whose element count is not a multiple of 16.
_BANKS = ((4, 1024, 768), (4, 768, 512), (3, 37, 41))
_LAYERS = 3


class _Layers(nn.Module):
    def __init__(self, mesh, generator: torch.Generator):
        super().__init__()

        def weight(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16)

        self.banks = nn.ParameterList(nn.Parameter(weight(*shape)) for _ in range(_LAYERS) for shape in _BANKS)
        self.router = nn.Parameter(weight(16, 768))
        # FSDP2-style shards on a 1D mesh, one of them 1,000 elements long.
        self.shards = nn.ParameterList(
            nn.Parameter(distribute_tensor(weight(*shape), mesh, [Shard(0)]))
            for shape in ((768, 768), (768,), (1000,))
        )
        self.plain = nn.Parameter(weight(4099))
        self.frozen = nn.Parameter(weight(64), requires_grad=False)


def _special(grad: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Signed zeros, bf16 subnormals and values whose fp32 squares are subnormal, at random places in ``grad``."""
    flat = grad.view(-1)
    values = torch.tensor(
        [0.0, -0.0, 1e-39, -1e-39, 9.2e-41, 3e-20, -1e-21, 1e-23, 7.5, -12.0], device=grad.device
    ).to(grad.dtype)
    # Distinct places: a repeated index would let either of two values land, differently from run to run.
    places = torch.randperm(flat.numel(), generator=generator, device=grad.device)[: values.numel() * 8]
    flat[places] = values.repeat(8)
    return grad


def _grads(model: _Layers, trainable: list[nn.Parameter], step: int) -> list[torch.Tensor | None]:
    """The step's local gradient for each of ``trainable``, ``None`` for the expert bank that idles at step 1 and an inf
    in the first bank's at the non-finite step. A shifted view of a larger buffer stands in for an FSDP2 grad off the
    16-byte boundary."""
    generator = torch.Generator(device="cuda").manual_seed(1000 + step)
    grads: list[torch.Tensor | None] = []
    for p in trainable:
        grad = torch.randn(to_local(p).shape, generator=generator, device="cuda").mul_(4).to(torch.bfloat16)
        if p is model.plain:
            buffer = torch.empty(grad.numel() + 1, dtype=grad.dtype, device="cuda")
            buffer[1:].copy_(grad.view(-1))
            grad = buffer[1:].view(grad.shape)
        grad = _special(grad, generator)
        if step == NON_FINITE_STEP and p is model.banks[0]:
            grad.view(-1)[7] = float("inf")
        grads.append(None if step == 1 and p is model.banks[1] else grad)
    return grads


def _run(divisor: int, max_norm: float, optimizer_cls, mesh) -> tuple[list[torch.Tensor], list[torch.Tensor], bool]:
    """Steps a fresh copy :data:`STEPS` times as the trainer does: the clip (sweep, norm, coefficient), the guard's
    skip flag, the step, the host settle. Returns the norms, every parameter and moment, and whether the expert grads
    reached the step undivided."""
    model = _Layers(mesh, torch.Generator(device="cuda").manual_seed(0))
    banks = list(model.banks)
    trainer = SingleGroupEPTrainer(model, banks, [model.router], divisor, fsdp_wrapped=True)
    trainer.optimizer = optimizer_cls(
        [(name, p) for name, p in model.named_parameters() if p.requires_grad], lr=1e-3, weight_decay=0.1
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    norms, deferred = [], True
    for step in range(STEPS):
        trainer.state.global_step = step
        grads = _grads(model, trainable, step)
        for p, grad in zip(trainable, grads, strict=True):
            # A DTensor parameter's gradient carries its placement, as FSDP2's reduce-scatter leaves it.
            if grad is not None and isinstance(p, DTensor):
                grad = DTensor.from_local(grad, p.device_mesh, p.placements, run_check=False)
            p.grad = grad
        sent = {id(p): grad.clone() for p, grad in zip(trainable, grads, strict=True) if grad is not None}
        norm = trainer.accelerator.clip_grad_norm_(list(model.parameters()), max_norm)
        norms.append(norm.clone())
        deferred &= all(p.grad is None or bitwise_equal(p.grad, sent[id(p)]) for p in banks)
        skip = ~torch.isfinite(norm)
        trainer.optimizer.skip_next_step_if(skip)
        trainer.optimizer.step()
        trainer.optimizer.settle_step(bool(skip))
        trainer.optimizer.zero_grad()
    tensors = [to_local(p).detach().clone() for p in trainable]
    tensors += [
        to_local(trainer.optimizer.state[p][key]).clone() for p in trainable for key in ("exp_avg", "exp_avg_sq")
    ]
    return norms, tensors, deferred


@contextlib.contextmanager
def _tensors_per_launch(width: int | None):
    """``None`` keeps the device's own launch width; 256 forces sm_100/103's multi-tensor launch on any GPU."""
    original = adamw_bf16._tensors_per_launch
    if width is not None:
        adamw_bf16._tensors_per_launch = lambda device: width
    try:
        yield
    finally:
        adamw_bf16._tensors_per_launch = original


def test_the_fold_keeps_every_bit_of_the_in_place_divide():
    """Divisors 2, 4 and 8 take the fold, 3 the in-place divide; a binding clip and a coefficient of 1; the device's
    launch width and 256. A fold that skipped the divide would move the weights, one that skipped the norm's discount
    the norms."""
    mesh = init_device_mesh("cuda", (1,))
    failures = []
    for width in (None, adamw_bf16._MAX_TENSORS_PER_LAUNCH):
        for divisor in (2, 4, 8, 3):
            for max_norm in (1.0, NO_CLIP):
                case = f"width={width} divisor={divisor} max_norm={max_norm}"
                with _tensors_per_launch(width):
                    stock_norms, stock, stock_deferred = _run(divisor, max_norm, InPlaceDivideAdamWBF16, mesh)
                    fold_norms, fold, fold_deferred = _run(divisor, max_norm, AdamWBF16, mesh)
                is_power_of_two = divisor & (divisor - 1) == 0
                if stock_deferred or fold_deferred != is_power_of_two:
                    failures.append(f"{case}: the sweep deferred stock={stock_deferred} fold={fold_deferred}")
                differing = [i for i, (a, b) in enumerate(zip(stock, fold, strict=True)) if not bitwise_equal(a, b)]
                if differing:
                    failures.append(f"{case}: {len(differing)} of {len(stock)} tensors differ, first {differing[:5]}")
                norm_bits = [bitwise_equal(a, b) for a, b in zip(stock_norms, fold_norms, strict=True)]
                if not all(norm_bits):
                    failures.append(f"{case}: norms differ at steps {[i for i, ok in enumerate(norm_bits) if not ok]}")
                if not torch.isinf(fold_norms[NON_FINITE_STEP]):
                    failures.append(f"{case}: premise: step {NON_FINITE_STEP} is not the non-finite one")
                print(f"  {case}: norms {[f'{n.item():.6g}' for n in fold_norms]}, {len(stock)} tensors compared")
    assert not failures, "\n".join(failures)
    print("  PASSED: the folded divide keeps every weight, moment and norm bit")


@gpu_test_main(exact_world_size=1, prefix="ep_grad_divide_fold", partial_state=False)
def run(ctx) -> dict:
    print(f"CUDA device: {torch.cuda.get_device_name(ctx.device)}, capability {torch.cuda.get_device_capability()}")
    checks: dict[str, bool] = {}
    record_check(
        checks, "fold_keeps_every_bit_of_the_in_place_divide", test_the_fold_keeps_every_bit_of_the_in_place_divide
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
