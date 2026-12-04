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
    """Sign s in ``e_a e_b = s e_{a ^ b}`` for Euclidean Cl(n, 0).

    Sorting the concatenated factors moves each generator of ``b`` past the generators of ``a``
    with a higher index, one sign flip per swap. Repeated generators then cancel with no extra
    sign because every generator squares to +1.
    """
    return 1 - 2 * (popcount(suffix_parity(a) & np.asarray(b, dtype=np.int64)) & 1)


def neg_mask_for(p: int, q: int) -> int:
    """Bitmask of the ``q`` negative-squaring generators (bits ``p .. p+q-1``) in ``Cl(p, q)``."""
    if p < 0 or q < 0:
        raise ValueError(f"signature (p, q) must be non-negative, got ({p}, {q})")
    return ((1 << q) - 1) << p


def metric_sign(a, b, neg_mask: int = 0) -> np.ndarray:
    """Sign s in ``e_a e_b = s e_{a ^ b}`` for ``Cl(p, q)`` with negative generators at ``neg_mask``."""
    if neg_mask == 0:
        return reorder_sign(a, b)
    a_arr = np.asarray(a, dtype=np.int64)
    b_arr = np.asarray(b, dtype=np.int64)
    flips = popcount(suffix_parity(a_arr) & b_arr) + popcount(a_arr & b_arr & neg_mask)
    return 1 - 2 * (flips & 1)


def blade_norm_signs(p: int, q: int) -> np.ndarray:
    """Sign of ``e_A * reverse(e_A)`` for every basis blade ``A`` in ``Cl(p, q)``.

    In ``Cl(p, q)``, reversing ``e_A`` cancels the reorder sign, leaving ``(-1)**popcount(A & neg_mask)``.
    For a vector ``v = sum v_i e_i``, ``<v reverse(v)>_0 = sum_{i<p} v_i^2 - sum_{i>=p} v_i^2``.
    """
    n = p + q
    mask = neg_mask_for(p, q)
    if mask == 0:
        return np.ones(1 << n, dtype=np.float32)
    return (1 - 2 * (popcount(np.arange(1 << n, dtype=np.int64) & mask) & 1)).astype(np.float32)


def grades(n: int) -> np.ndarray:
    """Grade of every basis blade of Cl(n, 0), in bitmask order."""
    return popcount(np.arange(1 << n))
