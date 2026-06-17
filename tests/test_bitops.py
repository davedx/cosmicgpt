"""Exhaustive round-trip tests for the bit-flip foundation.

If these don't hold, every downstream result is meaningless — so we test the
full bit range and the IEEE-754 semantics of sign/exponent/mantissa flips.
"""

import math

import numpy as np
import pytest
import torch

from cosmicgpt.faults import bitops


@pytest.mark.parametrize("np_dtype", [np.float16, np.float32, np.float64])
def test_flip_is_involutive_over_all_bits(np_dtype):
    """Flipping the same bit twice restores the original value, for every bit."""
    width = bitops.bit_width(np_dtype)
    value = 1.5  # exactly representable in all three formats
    for bit in range(width):
        once = bitops.flip_float_bit(value, bit, np_dtype)
        twice = bitops.flip_float_bit(once, bit, np_dtype)
        assert np.array([twice], dtype=np_dtype)[0] == np.array([value], dtype=np_dtype)[0]


def test_sign_bit_negates():
    assert bitops.flip_float_bit(1.0, 31, np.float32) == -1.0
    assert bitops.flip_float_bit(-2.5, 31, np.float32) == 2.5


def test_mantissa_flip_is_small_exponent_flip_is_large():
    base = 1.0
    low_mantissa = abs(bitops.flip_float_bit(base, 0, np.float32) - base)
    exponent = abs(bitops.flip_float_bit(base, 30, np.float32) - base)
    assert low_mantissa < 1e-3
    assert exponent > 1.0  # exponent flips are catastrophic


def test_region_classification_float32():
    assert bitops.bit_region(31, np.float32) == "sign"
    assert bitops.bit_region(23, np.float32) == "exponent"
    assert bitops.bit_region(30, np.float32) == "exponent"
    assert bitops.bit_region(22, np.float32) == "mantissa"
    assert bitops.bit_region(0, np.float32) == "mantissa"


def test_out_of_range_bit_raises():
    with pytest.raises(ValueError):
        bitops.flip_float_bit(1.0, 32, np.float32)


def test_flip_tensor_bit_in_place():
    t = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    old, new, region = bitops.flip_tensor_bit_(t, (0, 0), 31)
    assert old == 1.0
    assert new == -1.0
    assert region == "sign"
    assert t[0, 0].item() == -1.0  # mutated in place
    assert t[1, 1].item() == 4.0   # neighbors untouched


def test_exponent_flip_can_produce_nonfinite():
    # 1.0 has fp16 exponent 01111; setting the top exponent bit -> 11111 (all-ones)
    # with zero mantissa, which is the IEEE-754 encoding of infinity.
    flipped = bitops.flip_float_bit(1.0, 14, np.float16)
    assert math.isinf(flipped)
