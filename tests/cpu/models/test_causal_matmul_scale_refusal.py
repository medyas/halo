#!/usr/bin/env python
"""Tiled causal matmul attention refuses a scale of zero or below, whose masked scores its softmax would turn to NaN,
so such a call keeps the paths it took before; a positive scale passes that gate and meets the next one."""

import math

import pytest
import torch

from halo.models.attention.causal_matmul import causal_matmul_attention, supports_causal_matmul


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = torch.zeros(1, 2, 8, 16, dtype=torch.bfloat16)
    key = torch.zeros(1, 1, 8, 16, dtype=torch.bfloat16)
    return query, key, key.clone()


@pytest.mark.parametrize("scale", [-1.0, -0.0, 0.0, math.nan])
def test_a_scale_of_zero_or_below_is_refused(scale):
    assert not supports_causal_matmul(*_inputs(), scale)
    with pytest.raises(ValueError, match="a positive scale"):
        causal_matmul_attention(*_inputs(), scale)


def test_a_positive_scale_passes_the_scale_gate():
    """Off CUDA, so the next gate refuses it, naming the device and not the scale."""
    assert not supports_causal_matmul(*_inputs(), 1.0)
    with pytest.raises(ValueError, match="CUDA inputs") as refused:
        causal_matmul_attention(*_inputs(), 1.0)
    assert "scale" not in str(refused.value)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
