#!/usr/bin/env python
"""The fused head-norm rotary kernel, under Triton's interpreter, writes keys in the dtype upstream's rotary gives
them, the projection's promoted with the tables' (fp32 under autocast over fp32 parameters), and values in the
projection's, each near upstream's; the check flags keys rounded to the projection's dtype. The GPU suite holds the
numerics."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "HEAD_NORM_ROTARY_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.head_norm_rotary_reference import {check}
print({marker!r} + "|".join({check}()))
"""


def test_each_output_takes_upstreams_dtype():
    assert probe_findings(_PROBE.format(check="output_findings", marker=_MARKER), _MARKER) == []


def test_the_dtype_check_fails_its_negative_control():
    assert probe_findings(_PROBE.format(check="control_findings", marker=_MARKER), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
