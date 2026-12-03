"""Basis-blade bookkeeping for the Euclidean Clifford algebra Cl(n, 0).

A basis blade is a bitmask: bit i set means the generator e_{i+1} is a factor, and factors are
written in ascending order, so 0b101 is e1 e3. A multivector is a tensor whose last axis has
2**n entries indexed by that bitmask.
"""

from __future__ import annotations

import numpy as np


def popcount(x) -> np.ndarray:
    """Number of set bits, elementwise, for non-negative integers."""
    x = np.array(x, dtype=np.int64)
    if (x < 0).any():
        raise ValueError("popcount requires non-negative integers")
    count = np.zeros_like(x)
    while x.any():
        count += x & 1
        x >>= 1
    return count


def suffix_parity(a) -> np.ndarray:
    """Bit i of the result is the parity of the bits of ``a`` strictly above position i."""
    y = np.asarray(a, dtype=np.int64) >> 1
    shift = 1
    while shift < 64:
        y = y ^ (y >> shift)
        shift *= 2
    return y


def reorder_sign(a, b) -> np.ndarray:
    """Sign s in ``e_a e_b = s e_{a ^ b}``.

    Sorting the concatenated factors moves each generator of ``b`` past the generators of ``a``
    with a higher index, one sign flip per swap. Repeated generators then cancel with no extra
    sign because every generator squares to +1.
    """
    return 1 - 2 * (popcount(suffix_parity(a) & np.asarray(b, dtype=np.int64)) & 1)


def grades(n: int) -> np.ndarray:
    """Grade of every basis blade of Cl(n, 0), in bitmask order."""
    return popcount(np.arange(1 << n))
