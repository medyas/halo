#!/usr/bin/env python
"""The token permute's Triton row copy (``halo/kernels/moe_permute.py``) against ``index_select``, bit for bit, under
Triton's interpreter in a fresh process."""

import pytest
import torch

from halo.kernels import moe_permute
from tests.common.repo import probe_findings

_MARKER = "ROW_COPY_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_moe_permute_row_copy import row_copy_mismatches
print({marker!r} + "|".join(row_copy_mismatches()))
"""
# (source rows, hidden, source row stride, index length, dtype): a padded receive, a width off every vector, one row,
# none, and each element width. The lengths leave the last program part-filled.
CASES = (
    (37, 2816, 2816, 301, torch.bfloat16),
    (9, 2880, 3072, 77, torch.bfloat16),
    (5, 100, 100, 13, torch.float32),
    (3, 1025, 1040, 1, torch.bfloat16),
    (4, 64, 64, 0, torch.bfloat16),
    (6, 33, 48, 50, torch.uint8),
    (7, 40, 40, 9, torch.float64),
)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(moe_permute._BIT_DTYPES[tensor.element_size()])


def mismatch(got: torch.Tensor, want: torch.Tensor) -> bool:
    return got.dtype != want.dtype or got.shape != want.shape or not torch.equal(_bits(got), _bits(want))


def _random_bits(rows: int, width: int, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    """Every bit pattern, NaN payloads, signed zeros and subnormals included."""
    size = torch.empty(0, dtype=dtype).element_size()
    return torch.randint(0, 256, (rows, width * size), dtype=torch.uint8, generator=generator).view(dtype)


def row_copy_mismatches() -> list[str]:
    """Each case whose copy differs from ``index_select`` in any bit. Under ``TRITON_INTERPRET=1``."""
    generator = torch.Generator().manual_seed(0)
    findings = []
    for rows, hidden, stride, n_index, dtype in CASES:
        src = _random_bits(rows, stride, dtype, generator)[:, :hidden]
        index = torch.randint(0, rows, (n_index,), generator=generator)
        if mismatch(moe_permute._copy_rows(src, index), src.index_select(0, index)):
            findings.append(f"{rows}x{hidden} at row stride {stride}, {n_index} rows, {dtype}")
    return findings


def test_the_row_copy_matches_index_select_bit_for_bit():
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


def test_the_comparison_reports_a_one_bit_change():
    want = _random_bits(4, 8, torch.bfloat16, torch.Generator().manual_seed(1))
    nudged = want.clone()
    _bits(nudged)[2, 3] ^= 1
    assert mismatch(nudged, want) and not mismatch(want.clone(), want)


def test_a_token_tensor_that_is_not_a_matrix_raises():
    with pytest.raises(ValueError, match="2-D token matrix"):
        moe_permute._copy_rows(torch.zeros(2, 3, 4), torch.zeros(1, dtype=torch.long))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
