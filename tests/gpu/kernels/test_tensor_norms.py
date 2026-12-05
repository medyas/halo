#!/usr/bin/env python
"""The tensor-norm kernels (``halo/kernels/tensor_norms.py``) against ``torch._foreach_norm``, bit for bit: every lane
mapping, ragged tails, squares from overflow to below fp32's subnormal floor and more chunks than the cleanup's threads;
a swapped lane mapping caught by the comparison and by the self-check; the production EP clip and AdamWBF16 over 25
steps keeping every norm, weight and moment bit against torch's norm; and no compile after the first call."""

import os
from unittest.mock import patch

import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from triton.runtime.jit import JITFunction

from halo.kernels import tensor_norms
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.dtensor import to_local
from tests.common.equivalence.tensor_records import bitwise_equal
from tests.common.harness import gpu_test_main, record_check
from tests.common.single_group_ep_trainer import SingleGroupEPTrainer

CHUNK = 65536
TORCH_NORM = {"HALO_GRAD_NORM_KERNEL": "0"}
STEPS = 25
NON_FINITE_STEP = 7
# Far above any norm here: the clip hands the step a coefficient of exactly 1.
NO_CLIP = 1e9


def _torch_norms(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(torch._foreach_norm(tensors, dtype=torch.float32))


def _differing(got: torch.Tensor, want: torch.Tensor) -> list[int]:
    return torch.nonzero(got.view(torch.int32) != want.view(torch.int32)).flatten().tolist()


def _adversarial() -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(1)

    def randn(numel: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(numel, device="cuda", generator=generator) * scale).to(torch.bfloat16)

    buffer = randn(4 * CHUNK + 64)
    nan = randn(CHUNK)
    nan[77] = float("nan")
    return [
        randn(CHUNK),
        randn(CHUNK + 4),
        randn(CHUNK + 3),  # off torch's vectorized branch: the scalar lane mapping
        randn(5),
        randn(2048 * 7 + 12),
        randn(3 * CHUNK, 1e-20),  # squares near fp32's subnormal range
        randn(3 * CHUNK, 3e-23),  # squares below fp32's subnormal floor
        randn(CHUNK, 1e19),  # squares overflow
        torch.zeros(2 * CHUNK, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, device="cuda", dtype=torch.bfloat16),
        randn(600 * CHUNK + 4),  # more chunks than the cleanup's 512 threads
        buffer[1 : 1 + 2 * CHUNK],  # start off 8 bytes: the scalar mapping
        buffer[4 : 4 + 2 * CHUNK + 8],  # start 8 bytes past 16
        buffer[8 : 8 + 3 * CHUNK],  # start on 16 bytes
        nan,
        randn(64 * 1408 * 28).view(64, 1408, 28),  # an expert bank at a reduced width
    ]


def test_the_norms_are_torchs_bit_for_bit():
    tensors = _adversarial()
    calls = []
    real = tensor_norms._kernel_l2_norms
    with patch.object(tensor_norms, "_kernel_l2_norms", lambda ts: calls.append(1) or real(ts)):
        got = tensor_norms.tensor_l2_norms(tensors)
    assert calls, "the kernels did not run"
    differing = _differing(got, _torch_norms(tensors))
    assert not differing, f"tensors {differing} of {len(tensors)} differ from torch._foreach_norm in their bits"
    classes = {tensor_norms._class_of(t) for t in tensors if t.numel()}
    assert classes == set(tensor_norms._CLASSES), f"premise: the set reaches lane-mapping classes {classes} only"


def test_a_swapped_lane_mapping_is_caught():
    """Each tensor read with the other branch's lane mapping: the comparison sees it, and so does the self-check, which
    then sends the device to torch's op."""
    tensors = [t for t in _adversarial() if t.numel() and tensor_norms._class_of(t)[0]]
    device = tensors[0].device
    with patch.object(tensor_norms, "_class_of", lambda t: (False, False)):
        assert _differing(tensor_norms._kernel_l2_norms(tensors), _torch_norms(tensors)), (
            "the scalar lane mapping on vectorized tensors left every bit: the comparison cannot see an order change"
        )
        verdicts = dict(tensor_norms._self_check_verdicts)
        tensor_norms._self_check_verdicts.clear()
        try:
            assert not tensor_norms._passes_self_check(device), "the self-check passed a wrong kernel"
            assert not tensor_norms._takes_kernels(tensors), (
                "a device that failed the self-check still takes the kernels"
            )
        finally:
            tensor_norms._self_check_verdicts.clear()
            tensor_norms._self_check_verdicts.update(verdicts)


class _Layers(nn.Module):
    """Expert banks of a few chunks with ragged tails, a plain router, FSDP2-style DTensor shards and a plain parameter
    whose gradient starts off the 16-byte boundary."""

    def __init__(self, mesh):
        super().__init__()
        generator = torch.Generator(device="cuda").manual_seed(0)

        def weight(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16)

        self.banks = nn.ParameterList(
            nn.Parameter(weight(*shape)) for _ in range(3) for shape in ((4, 768, 512), (4, 512, 384), (3, 37, 41))
        )
        self.router = nn.Parameter(weight(16, 768))
        self.shards = nn.ParameterList(
            nn.Parameter(distribute_tensor(weight(*shape), mesh, [Shard(0)]))
            for shape in ((768, 768), (768,), (1000,))
        )
        self.plain = nn.Parameter(weight(4099))


def _grads(model: _Layers, trainable: list[nn.Parameter], step: int) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(1000 + step)
    grads = []
    for p in trainable:
        grad = torch.randn(to_local(p).shape, generator=generator, device="cuda").mul_(4).to(torch.bfloat16)
        grad.view(-1)[::97] = (1e-22 * step) if step % 2 else 0.0
        if p is model.plain:
            buffer = torch.empty(grad.numel() + 1, dtype=grad.dtype, device="cuda")
            buffer[1:].copy_(grad.view(-1))
            grad = buffer[1:].view(grad.shape)
        if step == NON_FINITE_STEP and p is model.banks[0]:
            grad.view(-1)[7] = float("inf")
        grads.append(grad)
    return grads


def _train(max_norm: float, mesh) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The trainer's clip (the single-group sweep with its folded divide, the norm, the deferred coefficient), the
    step guard and AdamWBF16's step, :data:`STEPS` times. Returns every norm, weight and moment."""
    model = _Layers(mesh)
    trainer = SingleGroupEPTrainer(model, list(model.banks), [model.router], 2, fsdp_wrapped=True)
    trainer.optimizer = AdamWBF16(
        [(name, p) for name, p in model.named_parameters() if p.requires_grad], lr=1e-3, weight_decay=0.1
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    norms = []
    for step in range(STEPS):
        trainer.state.global_step = step
        for p, grad in zip(trainable, _grads(model, trainable, step), strict=True):
            p.grad = (
                DTensor.from_local(grad, p.device_mesh, p.placements, run_check=False)
                if isinstance(p, DTensor)
                else grad
            )
        norm = trainer.accelerator.clip_grad_norm_(list(model.parameters()), max_norm)
        norms.append(norm.clone())
        skip = ~torch.isfinite(norm)
        trainer.optimizer.skip_next_step_if(skip)
        trainer.optimizer.step()
        trainer.optimizer.settle_step(bool(skip))
        trainer.optimizer.zero_grad()
    tensors = [to_local(p).detach().clone() for p in trainable]
    tensors += [to_local(trainer.optimizer.state[p][k]).clone() for p in trainable for k in ("exp_avg", "exp_avg_sq")]
    return norms, tensors


def test_the_clip_keeps_every_bit_of_torchs_norm():
    """A binding clip and a coefficient of 1, one step non-finite: the kernels' arm must run them, and keep the raw bits
    of every norm, weight and moment of torch's arm."""
    mesh = init_device_mesh("cuda", (1,))
    failures = []
    for max_norm in (1.0, NO_CLIP):
        calls = []
        real = tensor_norms._kernel_l2_norms
        with patch.object(tensor_norms, "_kernel_l2_norms", lambda ts: calls.append(1) or real(ts)):
            kernel_norms, kernel_tensors = _train(max_norm, mesh)
            kernel_calls = len(calls)
            with patch.dict(os.environ, TORCH_NORM):
                torch_norms, torch_tensors = _train(max_norm, mesh)
        if kernel_calls != len(calls) or kernel_calls < STEPS:
            failures.append(
                f"max_norm={max_norm}: kernel calls {kernel_calls} with the kernels, {len(calls) - kernel_calls} without"
            )
        steps = [i for i, (a, b) in enumerate(zip(kernel_norms, torch_norms, strict=True)) if not bitwise_equal(a, b)]
        if steps:
            failures.append(f"max_norm={max_norm}: norms differ at steps {steps}")
        tensors = [
            i for i, (a, b) in enumerate(zip(kernel_tensors, torch_tensors, strict=True)) if not bitwise_equal(a, b)
        ]
        if tensors:
            failures.append(
                f"max_norm={max_norm}: {len(tensors)} of {len(torch_tensors)} tensors differ, first {tensors[:5]}"
            )
        if not torch.isinf(kernel_norms[NON_FINITE_STEP]):
            failures.append(f"premise: step {NON_FINITE_STEP} is not the non-finite one")
        clipped = sum(float(n) > 1.0 for n in kernel_norms if torch.isfinite(n))
        print(
            f"  max_norm={max_norm}: {kernel_calls} kernel calls, {clipped} of {STEPS} norms above 1, {len(torch_tensors)} tensors"
        )
    assert not failures, "\n".join(failures)


def _binaries() -> set:
    return {
        (kernel.fn.__name__, str(device), key)
        for kernel in (tensor_norms._chunk_sums_kernel, tensor_norms._cleanup_kernel)
        if isinstance(kernel, JITFunction)
        for device, cache in kernel.device_caches.items()
        for key in cache[0]
    }


def test_no_kernel_compiles_after_the_first_call():
    """The first call's self-check builds every form; lists of any count, class mix and alignment build none."""
    tensor_norms.tensor_l2_norms([torch.ones(8, device="cuda", dtype=torch.bfloat16)])
    before = _binaries()
    buffer = torch.randn(40 * CHUNK + 64, device="cuda").to(torch.bfloat16)
    for start, count in ((0, 1), (1, 3), (4, 700), (8, 2), (3, 1)):
        size = (40 * CHUNK) // count
        tensor_norms.tensor_l2_norms([buffer[start + i * size : start + (i + 1) * size - i % 3] for i in range(count)])
    torch.cuda.synchronize()
    assert len(before) == 4, f"premise: the first call built {len(before)} binaries, not one per class and the cleanup"
    assert _binaries() == before, f"binaries built after the first call: {sorted(_binaries() - before)}"


@gpu_test_main(exact_world_size=1, prefix="tensor_norms", partial_state=False)
def run(ctx) -> dict:
    print(f"CUDA device: {torch.cuda.get_device_name(ctx.device)}, capability {torch.cuda.get_device_capability()}")
    checks: dict[str, bool] = {}
    record_check(checks, "the_norms_are_torchs_bit_for_bit", test_the_norms_are_torchs_bit_for_bit)
    record_check(checks, "a_swapped_lane_mapping_is_caught", test_a_swapped_lane_mapping_is_caught)
    record_check(checks, "the_clip_keeps_every_bit_of_torchs_norm", test_the_clip_keeps_every_bit_of_torchs_norm)
    record_check(checks, "no_kernel_compiles_after_the_first_call", test_no_kernel_compiles_after_the_first_call)
    return {"checks": checks}


if __name__ == "__main__":
    run()
