"""One rank of a single EP group with no TP, its experts plain tensors: the production EP clip and post-backward sweep
on a bare module, for tests that hold the deferred expert divide to the in-place one."""

from types import SimpleNamespace

import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin


class InPlaceDivideAdamWBF16(AdamWBF16):
    """AdamWBF16 without ``defer_grad_divide``, so the sweep divides the expert gradients in place: the stock path."""

    @property
    def defer_grad_divide(self):
        raise AttributeError("defer_grad_divide")


class SingleGroupEPTrainer(DistributedTrainerMixin):
    """The sweep's collective-free single-group branch, dividing by ``divisor``. ``fsdp_wrapped`` sends DTensor grads
    to the ``fsdp_full`` norm bucket, reduced over their own 1D mesh."""

    def __init__(
        self,
        model: nn.Module,
        expert_params: list[nn.Parameter],
        ep_params: list[nn.Parameter],
        divisor: int,
        *,
        fsdp_wrapped: bool = False,
    ):
        self.model = model
        self.optimizer = None
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self.accelerator = SimpleNamespace()
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            stage_world_size=divisor,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            expert_replica_group=None,
            dispatch_ep_group=None,
            expert_tp_group=None,
            is_deferred_dp=False,
        )
        self._expert_ids = {id(p) for p in expert_params}
        self._ep_ids = {id(p) for p in ep_params}
        self._fsdp_wrapped = fsdp_wrapped
        self._pp_chain_group = None
        self._pp_stage_group = None
        self._device_mesh = None
        self._param_id_caches = {}
        self._install_ep_clip()

    def _ep_layers(self) -> list:
        return [object()]

    def _get_sharded_expert_param_ids(self) -> set[int]:
        return self._expert_ids

    def _get_ep_param_ids(self) -> set[int]:
        return self._ep_ids

    def _tp_sharded_plain_param_ids(self) -> set[int]:
        return set()
