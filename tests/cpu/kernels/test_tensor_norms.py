"""``tensor_l2_norms`` takes the kernels only for a list torch fast-paths as one, all contiguous CUDA bf16 on one device
outside autograd, on a device that passed the self-check and with ``HALO_GRAD_NORM_KERNEL`` on; any other list gets
torch's own op. Each tensor's lane-mapping class follows torch's vectorized-branch test."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.kernels import tensor_norms

CUDA = torch.device("cuda", 0)


def _fake(
    *, numel: int = 1024, start: int = 4096, device=CUDA, dtype=torch.bfloat16, contiguous=True, requires_grad=False
):
    return SimpleNamespace(
        numel=lambda: numel,
        data_ptr=lambda: start,
        device=device,
        dtype=dtype,
        is_contiguous=lambda: contiguous,
        requires_grad=requires_grad,
    )


@pytest.fixture
def passing_self_check(monkeypatch):
    monkeypatch.delenv("HALO_GRAD_NORM_KERNEL", raising=False)
    monkeypatch.setattr(tensor_norms, "_passes_self_check", lambda device: True)


def test_a_fast_path_list_takes_the_kernels(passing_self_check):
    assert tensor_norms._takes_kernels([_fake(), _fake(numel=7, start=4098)])


@pytest.mark.parametrize(
    "odd_one",
    [
        _fake(dtype=torch.float32),
        _fake(dtype=torch.float16),
        _fake(contiguous=False),
        _fake(device=torch.device("cuda", 1)),
    ],
    ids=["fp32", "fp16", "non-contiguous", "other-device"],
)
def test_one_tensor_off_the_fast_path_sends_the_whole_list_to_torch(passing_self_check, odd_one):
    assert not tensor_norms._takes_kernels([_fake(), odd_one, _fake()])


def test_a_tensor_autograd_tracks_goes_to_torch(passing_self_check):
    tracked = [_fake(), _fake(requires_grad=True)]
    assert not tensor_norms._takes_kernels(tracked)
    with torch.no_grad():
        assert tensor_norms._takes_kernels(tracked)


def test_the_switch_and_a_failed_self_check_go_to_torch(monkeypatch, passing_self_check):
    monkeypatch.setenv("HALO_GRAD_NORM_KERNEL", "0")
    assert not tensor_norms._takes_kernels([_fake()])
    monkeypatch.setenv("HALO_GRAD_NORM_KERNEL", "1")
    monkeypatch.setattr(tensor_norms, "_passes_self_check", lambda device: False)
    assert not tensor_norms._takes_kernels([_fake()])


def test_cpu_and_empty_lists_take_torchs_op():
    tensors = [torch.randn(n).to(torch.bfloat16) for n in (5, 70000, 0)]
    with patch.object(tensor_norms, "_kernel_l2_norms", side_effect=AssertionError("kernels on a CPU list")):
        got = tensor_norms.tensor_l2_norms(tensors)
        with pytest.raises(RuntimeError):
            tensor_norms.tensor_l2_norms([])
    want = torch.stack(torch._foreach_norm(tensors, dtype=torch.float32))
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize(
    ("numel", "start", "expected"),
    [
        (4096, 4096, (True, True)),
        (4096, 4104, (True, False)),  # 8 bytes past 16: torch's vector branch, no 16-byte loads
        (4096, 4098, (False, False)),  # start off 8 bytes
        (4097, 4096, (False, False)),  # element count off a multiple of 4
        (4100, 4112, (True, True)),
    ],
)
def test_the_lane_mapping_class_follows_torchs_vector_branch(numel, start, expected):
    assert tensor_norms._class_of(_fake(numel=numel, start=start)) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
