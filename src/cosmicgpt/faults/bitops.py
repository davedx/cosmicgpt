"""Bit-level primitives — the load-bearing foundation of the simulator.

Flipping the *right* bit of an IEEE-754 float is fiddly and everything downstream
depends on it being correct, so this module is intentionally small, explicit, and
exhaustively tested (see ``tests/test_bitops.py``).

Bit indexing convention: bit 0 is the least-significant bit. For float32 that means
bits 0-22 are the mantissa, 23-30 the exponent, and 31 the sign.
"""

from __future__ import annotations

import numpy as np
import torch

# float dtype -> (numpy float view, numpy unsigned-int view of same width, bit width)
_FLOAT_SPECS = {
    np.dtype(np.float64): (np.uint64, 64),
    np.dtype(np.float32): (np.uint32, 32),
    np.dtype(np.float16): (np.uint16, 16),
}

_TORCH_TO_NUMPY = {
    torch.float64: np.float64,
    torch.float32: np.float32,
    torch.float16: np.float16,
}


def bit_width(np_dtype) -> int:
    return _FLOAT_SPECS[np.dtype(np_dtype)][1]


def flip_float_bit(value: float, bit: int, np_dtype=np.float32) -> float:
    """Return ``value`` (encoded as ``np_dtype``) with a single bit toggled."""
    np_dtype = np.dtype(np_dtype)
    uint_view, width = _FLOAT_SPECS[np_dtype]
    if not 0 <= bit < width:
        raise ValueError(f"bit {bit} out of range for {np_dtype} ({width} bits)")
    arr = np.array([value], dtype=np_dtype)
    iview = arr.view(uint_view)
    iview[0] ^= uint_view(1) << uint_view(bit)
    return float(arr[0])


def bit_region(bit: int, np_dtype=np.float32) -> str:
    """Classify a bit as sign / exponent / mantissa for human-readable annotation."""
    np_dtype = np.dtype(np_dtype)
    width = _FLOAT_SPECS[np_dtype][1]
    mantissa_bits = {np.dtype(np.float64): 52, np.dtype(np.float32): 23, np.dtype(np.float16): 10}[np_dtype]
    if bit == width - 1:
        return "sign"
    if bit >= mantissa_bits:
        return "exponent"
    return "mantissa"


def set_float_bit(value: float, bit: int, level: int, np_dtype=np.float32) -> float:
    """Return ``value`` with a single bit forced to ``level`` (0 or 1) — a stuck-at fault."""
    np_dtype = np.dtype(np_dtype)
    uint_view, width = _FLOAT_SPECS[np_dtype]
    if not 0 <= bit < width:
        raise ValueError(f"bit {bit} out of range for {np_dtype} ({width} bits)")
    arr = np.array([value], dtype=np_dtype)
    iview = arr.view(uint_view)
    mask = uint_view(1) << uint_view(bit)
    if level:
        iview[0] |= mask
    else:
        iview[0] &= ~mask
    return float(arr[0])


def flip_tensor_bit_(tensor: torch.Tensor, index, bit: int) -> tuple[float, float, str]:
    """Flip one bit of one element of ``tensor`` in place.

    Returns ``(old_value, new_value, region)``.
    """
    np_dtype = _TORCH_TO_NUMPY[tensor.dtype]
    old = float(tensor[index].item())
    new = flip_float_bit(old, bit, np_dtype)
    with torch.no_grad():
        tensor[index] = new
    return old, new, bit_region(bit, np_dtype)


def set_tensor_bit_(tensor: torch.Tensor, index, bit: int, level: int) -> tuple[float, float, str]:
    """Force one bit of one element of ``tensor`` to ``level`` in place (stuck-at)."""
    np_dtype = _TORCH_TO_NUMPY[tensor.dtype]
    old = float(tensor[index].item())
    new = set_float_bit(old, bit, level, np_dtype)
    with torch.no_grad():
        tensor[index] = new
    return old, new, bit_region(bit, np_dtype)
