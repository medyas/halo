"""The binary each launch of a Triton kernel selects, recorded on any device by Triton's keying rules: a pointer's dtype
and 16-byte alignment, an integer's width and its value's class (one, a multiple of 16, any other), each unless the
kernel opts the argument out, a float's width, every constexpr and every launch option. A warm-up has to launch every
binary its hot path selects; a missed one compiles mid-step."""

from __future__ import annotations

import torch
from triton.runtime.jit import JITFunction

_ALIGNMENT = 16
_INT32 = range(-(2**31), 2**31)


def _integer_key(value: int, specialized: bool) -> tuple:
    width = "i32" if value in _INT32 else "u64" if value >= 2**63 else "i64"
    if not specialized:
        return (width,)
    return (width, "one" if value == 1 else "multiple of 16" if value % _ALIGNMENT == 0 else "other")


def binary_key(kernel: JITFunction, args: tuple, kwargs: dict) -> tuple:
    """The key Triton's cache would look ``kernel``'s launch with ``args`` and ``kwargs`` up under."""
    names = [param.name for param in kernel.params]
    bound = dict(zip(names, args, strict=False)) | {name: value for name, value in kwargs.items() if name in names}
    key = []
    for param in kernel.params:
        value = bound[param.name]
        if param.is_constexpr:
            key.append((param.name, value))
        elif isinstance(value, torch.Tensor):
            aligned = not param.do_not_specialize_on_alignment and value.data_ptr() % _ALIGNMENT == 0
            key.append((param.name, value.dtype, "aligned" if aligned else "unaligned"))
        elif isinstance(value, bool):
            key.append((param.name, "i1"))
        elif isinstance(value, int):
            key.append((param.name, *_integer_key(value, not param.do_not_specialize)))
        elif isinstance(value, float):
            key.append((param.name, "fp32"))
        else:
            raise TypeError(
                f"{kernel.fn.__name__}: argument {param.name} is a {type(value).__name__}, which this model of keying does not cover"
            )
    options = tuple(sorted((name, value) for name, value in kwargs.items() if name not in names))
    return (kernel.fn.__name__, *key, options)


class RecordingKernel:
    """Stands in for ``kernel`` at its launch site: ``kernel[grid](*args, **kwargs)`` records the binary it selects
    and launches nothing."""

    def __init__(self, kernel: JITFunction):
        self.kernel = kernel
        self.binaries: set[tuple] = set()

    def __getitem__(self, grid):
        return self._launch

    def _launch(self, *args, **kwargs) -> None:
        self.binaries.add(binary_key(self.kernel, args, kwargs))
