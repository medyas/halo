"""``_top_level_model`` unwraps ``self.model`` once per model object: a repeat call walks nothing, a replaced
``self.model`` (``torch.compile``, a pipeline stage, accelerate's prepare) is unwrapped afresh, and the wrap's reset
drops the memo."""

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from halo.trainers import distributed_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin


class _WrapConfigured(Exception):
    pass


class _Wrapper(nn.Module):
    """A container accelerate's recursive unwrap peels, as it does DDP's."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.module = inner


class _Trainer:
    _top_level_model = DistributedTrainerMixin._top_level_model

    def __init__(self, model: nn.Module):
        self.model = model
        self.parallelism_config = None
        self._param_id_caches = {}

    def _install_grad_accum_window(self) -> None:
        """The wrap's first step after its cache resets."""
        raise _WrapConfigured


@pytest.fixture
def unwraps():
    calls = []
    real = distributed_trainer.unwrap_framework_wrappers

    def counting(model):
        calls.append(model)
        return real(model)

    with patch.object(distributed_trainer, "unwrap_framework_wrappers", counting):
        yield calls


def test_a_repeat_call_returns_the_same_model_without_unwrapping_again(unwraps):
    inner = nn.Linear(2, 2)
    trainer = _Trainer(_Wrapper(inner))
    assert all(trainer._top_level_model() is inner for _ in range(3))
    assert len(unwraps) == 1


@pytest.mark.parametrize(
    "rewrap", [_Wrapper, torch.compile, lambda inner: inner], ids=["container", "compile", "bare"]
)
def test_a_replaced_model_is_unwrapped_afresh(unwraps, rewrap):
    trainer = _Trainer(_Wrapper(nn.Linear(2, 2)))
    trainer._top_level_model()
    replacement = nn.Linear(3, 3)
    trainer.model = rewrap(replacement)
    assert trainer._top_level_model() is replacement
    assert len(unwraps) == 2


def test_the_wrap_drops_the_memo(unwraps):
    wrapper = _Wrapper(nn.Linear(2, 2))
    trainer = _Trainer(wrapper)
    trainer._top_level_model()
    replacement = nn.Linear(3, 3)
    wrapper.module = replacement
    assert trainer._top_level_model() is not replacement, (
        "an in-place rebind under the same self.model must still hit the memo, else this test proves nothing"
    )
    with pytest.raises(_WrapConfigured):
        DistributedTrainerMixin._configure_wrapped_model(trainer)
    assert trainer._top_level_model() is replacement
    assert len(unwraps) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
