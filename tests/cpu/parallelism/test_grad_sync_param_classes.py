#!/usr/bin/env python
"""Which grad sync each trainable parameter gets, read off real FSDP2-style DTensor parameters: the deferred EP sweep's
expert / world / replica classes in model order, the TP sweep's plan-sharded skip, and the parameter lists both the sweep
and the installed global-norm clip memoize until the wrap replaces the Parameter objects."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.distributed import fake_process_group
from tests.common.ep_stubs import StubEPLayerBase

E, H, M = 2, 4, 8
EP_GROUP = 2
DEFERRED = SimpleNamespace(is_deferred_dp=True, ep_group_size=EP_GROUP)
NOT_DEFERRED = SimpleNamespace(is_deferred_dp=False, ep_group_size=EP_GROUP)
# name -> the class the deferred sweep owes it; a frozen parameter joins none.
CLASS_OF = {
    "embed.weight": "world",
    "moe.gate.weight": "world",  # the router: an EP-layer parameter, replicated
    "moe.down_proj": "expert",
    "moe.gate_proj": "expert",
    "shard": "replica",  # a non-EP FSDP shard over the EP group
}


class _StubEPLayer(StubEPLayerBase):
    def __init__(self):
        super().__init__()
        self.ep_config = SimpleNamespace(experts_fsdp_managed=False)
        self.gate = nn.Linear(H, E, bias=False)
        # Declared against the layout's own order, so a list taken from the layer, not the model, would show.
        self.down_proj = nn.Parameter(torch.randn(E, M, H))
        self.gate_proj = nn.Parameter(torch.randn(E, H, M))


class _Model(nn.Module):
    def __init__(self, ep_mesh, hsdp_mesh):
        super().__init__()
        self.embed = nn.Linear(H, H, bias=False)
        self.moe = _StubEPLayer()
        self.shard = nn.Parameter(DTensor.from_local(torch.zeros(2), ep_mesh, [Shard(0)], run_check=False))
        # Off the EP-group mesh, which only a trainable shard may not be.
        self.hsdp = nn.Parameter(
            DTensor.from_local(torch.zeros(2), hsdp_mesh, [Replicate(), Shard(0)], run_check=False),
            requires_grad=False,
        )
        self.frozen = nn.Parameter(torch.zeros(2), requires_grad=False)


class _BaseTrainer:
    def _clip_grad_norm(self, model):
        return "base"


class _WrapConfigured(Exception):
    pass


class _Trainer(EPLayersMixin, GradientSyncMixin, GradientClippingMixin, _BaseTrainer):
    def __init__(self, model: nn.Module):
        self.model = model
        self._param_id_caches = {}
        self.parallelism_config = SimpleNamespace()
        self.args = SimpleNamespace(max_grad_norm=1.0)
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)

    def _top_level_model(self) -> nn.Module:
        return self.model

    def _install_grad_accum_window(self) -> None:
        """The wrap's first step after its cache resets."""
        raise _WrapConfigured


@pytest.fixture
def meshes():
    with fake_process_group(0, EP_GROUP):
        yield SimpleNamespace(
            ep=init_device_mesh("cpu", (EP_GROUP,)),
            hsdp=init_device_mesh("cpu", (1, EP_GROUP), mesh_dim_names=("dp_replicate", "dp_shard")),
            tp=init_device_mesh("cpu", (EP_GROUP,), mesh_dim_names=("tp",)),
        )


def _names(model: nn.Module, params: list) -> list[str]:
    name_of = {id(param): name for name, param in model.named_parameters()}
    return [name_of.get(id(param), "<not a live parameter>") for param in params]


def _expected(model: nn.Module, ep_cfg) -> tuple[list[str], list[str], list[str]]:
    classes = {name: cls for name, cls in CLASS_OF.items() if cls != "replica" or ep_cfg.is_deferred_dp}
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    return tuple([name for name in trainable if classes.get(name) == cls] for cls in ("expert", "world", "replica"))


def _classes(trainer: _Trainer, ep_cfg) -> tuple[list[str], ...]:
    return tuple(_names(trainer.model, params) for params in trainer._classify_deferred_params(ep_cfg))


def _rewrap_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Replaces every Parameter object, as FSDP2's wrap does; the caller keeps the displaced ones, so their ids cannot be
    recycled into a false match."""
    displaced = []
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            displaced.append(param)
            setattr(module, name, nn.Parameter(param.detach().clone(), requires_grad=param.requires_grad))
    return displaced


def _configure_wrap(trainer: _Trainer) -> None:
    with pytest.raises(_WrapConfigured):
        DistributedTrainerMixin._configure_wrapped_model(trainer)


@pytest.mark.parametrize("ep_cfg", [DEFERRED, NOT_DEFERRED], ids=["deferred_dp", "single_scope"])
def test_each_trainable_param_lands_in_its_class_in_model_order(meshes, ep_cfg):
    model = _Model(meshes.ep, meshes.hsdp)
    assert isinstance(model.shard, DTensor) and isinstance(model.shard, nn.Parameter)
    trainer = _Trainer(model)
    expected = _expected(model, ep_cfg)
    assert expected[0] and expected[1], "the fixture must hold experts and world params"
    assert _classes(trainer, ep_cfg) == expected


def test_a_trainable_shard_off_the_ep_group_mesh_raises_and_a_frozen_one_does_not(meshes):
    trainer = _Trainer(_Model(meshes.ep, meshes.hsdp))
    trainer._classify_deferred_params(DEFERRED)
    trainer.model.hsdp.requires_grad_(True)
    with pytest.raises(RuntimeError, match="must not set is_deferred_dp"):
        trainer._classify_deferred_params(DEFERRED)
    # Outside deferred DP no replica average runs, so the mesh is never read.
    assert _classes(trainer, NOT_DEFERRED) == _expected(trainer.model, NOT_DEFERRED)


def test_requires_grad_is_read_on_every_call(meshes):
    trainer = _Trainer(_Model(meshes.ep, meshes.hsdp))
    before = _classes(trainer, DEFERRED)
    for param in (trainer.model.embed.weight, trainer.model.moe.gate_proj, trainer.model.shard):
        param.requires_grad_(False)
    frozen = _classes(trainer, DEFERRED)
    assert frozen == _expected(trainer.model, DEFERRED)
    assert "embed.weight" not in frozen[1] and "moe.gate_proj" not in frozen[0] and frozen[2] == []
    for param in (trainer.model.embed.weight, trainer.model.moe.gate_proj, trainer.model.shard):
        param.requires_grad_(True)
    assert _classes(trainer, DEFERRED) == before


def test_the_wrap_resets_the_classification_to_the_new_parameters(meshes):
    trainer = _Trainer(_Model(meshes.ep, meshes.hsdp))
    trainer._get_ep_param_ids()  # setup reads the id sets before the wrap
    expected = _classes(trainer, DEFERRED)

    displaced = _rewrap_parameters(trainer.model)
    stale = trainer._classify_deferred_params(DEFERRED)
    assert all(any(param is old for old in displaced) for params in stale for param in params), (
        "without the wrap's reset the memo must still name the replaced objects, else this test proves nothing"
    )

    _configure_wrap(trainer)
    assert _classes(trainer, DEFERRED) == expected


def test_a_new_model_object_is_classified_afresh(meshes):
    """The PP split hands the trainer its stage."""
    trainer = _Trainer(_Model(meshes.ep, meshes.hsdp))
    trainer._classify_deferred_params(DEFERRED)
    stage = nn.Module()
    stage.embed = nn.Linear(H, H, bias=False)
    trainer.model = stage
    assert _classes(trainer, DEFERRED) == ([], ["embed.weight"], [])


def test_the_installed_global_clip_takes_the_model_parameters_in_order(meshes):
    model = _Model(meshes.ep, meshes.hsdp)
    trainer = _Trainer(model)
    calls = []

    def clip(parameters, max_norm, norm_type=2):
        calls.append((list(parameters), max_norm))
        return torch.tensor(0.0)

    trainer.accelerator.clip_grad_norm_ = trainer._installed_global_norm_clip = clip

    def received() -> list:
        params, max_norm = calls[-1]
        assert max_norm == trainer.args.max_grad_norm
        return params

    for _ in range(2):
        trainer._clip_grad_norm(model)
        params = received()
        assert len(params) == len(list(model.parameters()))
        assert all(got is live for got, live in zip(params, model.parameters(), strict=True))

    displaced = _rewrap_parameters(model)
    trainer._clip_grad_norm(model)
    assert all(any(param is old for old in displaced) for param in received()), "the memo must be sticky"
    _configure_wrap(trainer)
    trainer._clip_grad_norm(model)
    assert all(got is live for got, live in zip(received(), model.parameters(), strict=True))


def test_any_other_clip_takes_the_base_trainer_path(meshes):
    """A clip this trainer did not install (QLoRA's wrapper, the PP clip, accelerate's own) walks the model itself."""
    trainer = _Trainer(_Model(meshes.ep, meshes.hsdp))
    trainer._installed_global_norm_clip = lambda parameters, max_norm, norm_type=2: pytest.fail("not installed")
    trainer.accelerator.clip_grad_norm_ = lambda parameters, max_norm, norm_type=2: pytest.fail("reached directly")
    assert trainer._clip_grad_norm(trainer.model) == "base"


def test_the_tp_sweep_skips_only_plan_sharded_params(meshes):
    """A DTensor with a ``tp`` dim is complete per shard; one without is an FSDP shard of a TP replica, which the sweep
    must average; a plain parameter is a replica."""
    plain = nn.Parameter(torch.zeros(2))
    plain.grad = torch.full((2,), 1.0)
    dp_shard = nn.Parameter(DTensor.from_local(torch.zeros(2), meshes.hsdp, [Replicate(), Shard(0)], run_check=False))
    dp_shard.grad = DTensor.from_local(torch.full((2,), 2.0), meshes.hsdp, [Replicate(), Shard(0)], run_check=False)
    tp_shard = nn.Parameter(DTensor.from_local(torch.zeros(2), meshes.tp, [Shard(0)], run_check=False))
    tp_shard.grad = DTensor.from_local(torch.full((2,), 3.0), meshes.tp, [Shard(0)], run_check=False)
    host = SimpleNamespace(
        state=SimpleNamespace(global_step=0),
        parallelism_config=SimpleNamespace(fp32_grad_reduce=False),
        _device_mesh=meshes.tp,
        _tp_sharded_plain_param_ids=lambda: set(),
        _tp_per_head_norm_param_ids=lambda: set(),
    )
    reduced = []
    with patch(
        "halo.trainers.parallelism.grad_sync.reduce_grads_bucketed",
        lambda grads, op, group, fp32: reduced.append([grad.tolist() for grad in grads]),
    ):
        DistributedTrainerMixin._sync_tp_replicated_grads(host, [plain, dp_shard, tp_shard])
    assert reduced == [[[1.0, 1.0], [2.0, 2.0]], []], reduced


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
