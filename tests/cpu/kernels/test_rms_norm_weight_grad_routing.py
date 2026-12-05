#!/usr/bin/env python
"""The RMSNorm weight-gradient kernel takes only rows torch would give its single-pass kernel, on a form the self-check
admitted, with a row base on the alignment its binary assumes; the knob and a width off 32 columns keep torch's kernel
without compiling; and every launch a step makes selects the binary the self-check's probe built, whatever its row
count or rstd's alignment. The bits are the GPU suite's."""

import logging

import pytest
import torch

from halo.kernels import rms_norm_weight_grad as wg
from tests.common.triton_binaries import RecordingKernel

_CPU = torch.device("cpu")
_BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def isolated_forms(monkeypatch):
    monkeypatch.setattr(wg, "_verified_forms", set())
    monkeypatch.setattr(wg, "_half_the_gpu", lambda device: 74)
    monkeypatch.setattr(wg, "_tile_counter", lambda device: torch.zeros(wg._WIDE_TILES, dtype=torch.int32))
    monkeypatch.delenv("HALO_NORM_WEIGHT_GRAD_KERNEL", raising=False)


def _refuse_probe(*args):
    raise AssertionError("the self-check ran")


def test_the_knob_keeps_torchs_kernel(monkeypatch):
    monkeypatch.setenv("HALO_NORM_WEIGHT_GRAD_KERNEL", "0")
    monkeypatch.setattr(wg, "_kernel_mismatch", _refuse_probe)
    wg._verify_kernel(_CPU, _BF16, 256)
    assert not wg._verified_forms


def test_a_width_off_32_columns_keeps_torchs_kernel(monkeypatch):
    monkeypatch.setattr(wg, "_kernel_mismatch", _refuse_probe)
    wg._verify_kernel(_CPU, _BF16, 100)
    assert not wg._verified_forms


def test_a_mismatch_keeps_torchs_kernel_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(wg, "_kernel_mismatch", lambda *args: "torch.float32")
    with caplog.at_level(logging.WARNING, logger=wg.__name__):
        wg._verify_kernel(_CPU, _BF16, 256)
    assert not wg._verified_forms
    assert "keep torch's weight-gradient kernel" in caplog.text
    monkeypatch.setattr(wg, "_kernel_mismatch", lambda *args: None)
    wg._verify_kernel(_CPU, _BF16, 256)
    assert wg._verified_forms == {(_CPU, _BF16, 256)}


def _rows(rows: int, width: int, dtype=_BF16) -> torch.Tensor:
    return torch.zeros(rows, width, dtype=dtype)


@pytest.mark.parametrize(
    ("rows", "width", "taken"),
    [
        (255, 256, False),  # torch's smaller tiles
        (256, 256, True),
        (4097, 256, True),
        (65536, 256, True),
        (65537, 256, False),  # torch splits a narrow norm's rows
        (65537, 2816, True),  # a norm filling half the GPU stays single-pass
    ],
)
def test_routing_follows_torchs_single_pass_kernel(rows, width, taken):
    wg._verified_forms.update({(_CPU, _BF16, 256), (_CPU, _BF16, 2816)})
    x = _rows(rows, width)
    assert wg._takes_kernel(x, x, width) is taken


def test_an_unadmitted_form_or_a_shifted_row_base_keeps_torchs_kernel():
    wg._verified_forms.add((_CPU, _BF16, 256))
    x = _rows(1024, 256)
    assert wg._takes_kernel(x, x, 256)
    assert not wg._takes_kernel(x.half(), x.half(), 256)
    shifted = torch.zeros(1024 * 256 + 1, dtype=_BF16)[1:].view(1024, 256)
    assert not wg._takes_kernel(x, shifted, 256)
    assert not wg._takes_kernel(x, _rows(256, 1024)[:, ::4], 256)


def _fake_torch_backward(grad, x, shape, rstd, weight, mask):
    return None, torch.zeros_like(weight)


@pytest.mark.parametrize("width", [256, 2816])
def test_a_step_selects_only_the_probes_binary(monkeypatch, width):
    """Row counts on and off the tiles and an rstd row 4 bytes off alignment select the binary the probe built; rows in
    a dtype the probe did not run, the negative control, select another."""
    monkeypatch.setattr(torch.ops.aten, "_fused_rms_norm_backward", _fake_torch_backward)
    recorder = RecordingKernel(wg._weight_grad_kernel)
    monkeypatch.setattr(wg, "_weight_grad_kernel", recorder)
    wg._kernel_mismatch(_CPU, _BF16, width)
    warmed = set(recorder.binaries)
    recorder.binaries.clear()
    wg._verified_forms.add((_CPU, _BF16, width))
    weight = torch.ones(width, dtype=_BF16)
    for rows in (256, 257, 1001, 65536):
        x = _rows(rows, width)
        rstd = torch.ones(3, rows)[1] if rows % 4 else torch.ones(rows + 1)[1:]
        wg.rms_norm_weight_grad(x, x, rstd, weight, width)
    assert recorder.binaries and recorder.binaries <= warmed, recorder.binaries - warmed
    x = _rows(512, width, torch.float16)
    wg._weight_grad(x, x, torch.ones(512), width)
    assert recorder.binaries - warmed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
