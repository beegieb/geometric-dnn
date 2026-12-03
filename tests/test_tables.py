"""Integer tables: blade signs and the Pauli-string representation."""

import numpy as np
import pytest

from gdnn.blades import popcount, reorder_sign
from gdnn.pauli import euclidean_rep


def test_popcount_rejects_negative_integers():
    with pytest.raises(ValueError):
        popcount(-1)


def sign_by_sorting(a: int, b: int) -> int:
    """Count adjacent swaps while bubble-sorting the concatenated generator lists."""
    factors = [i for i in range(16) if a >> i & 1] + [i for i in range(16) if b >> i & 1]
    sign = 1
    for end in range(len(factors), 1, -1):
        for i in range(end - 1):
            if factors[i] > factors[i + 1]:
                factors[i], factors[i + 1] = factors[i + 1], factors[i]
                sign = -sign
    return sign


def test_reorder_sign_matches_explicit_sorting():
    dim = 1 << 6
    a, b = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
    expected = np.vectorize(sign_by_sorting)(a, b)
    assert (reorder_sign(a, b) == expected).all()


def blade_matrix(rep, blade: int, block: int = 0) -> np.ndarray:
    size = rep.size
    c = np.arange(size)
    out = np.zeros((size, size), dtype=complex)
    signs = (-1.0) ** np.array([bin(int(rep.z[blade]) & int(k)).count("1") for k in c])
    out[c ^ rep.x[blade], c] = 1j ** rep.phase[block, blade] * signs
    return out


@pytest.mark.parametrize("n", range(1, 11))
def test_generators_square_to_one_anticommute_and_are_hermitian(n):
    rep = euclidean_rep(n)
    eye = np.eye(rep.size)
    for block in range(rep.blocks):
        gens = [blade_matrix(rep, 1 << i, block) for i in range(n)]
        for i, g in enumerate(gens):
            assert np.allclose(g @ g, eye)
            assert np.allclose(g, g.conj().T)
            for h in gens[:i]:
                assert np.allclose(g @ h, -h @ g)


@pytest.mark.parametrize("n", range(1, 11))
def test_blade_tables_are_ordered_products_of_generators(n):
    rep = euclidean_rep(n)
    rng = np.random.default_rng(n)
    for block in range(rep.blocks):
        for blade in rng.integers(0, 1 << n, size=20):
            expected = np.eye(rep.size, dtype=complex)
            for i in range(n):
                if blade >> i & 1:
                    expected = expected @ blade_matrix(rep, 1 << i, block)
            assert np.allclose(blade_matrix(rep, int(blade), block), expected)


@pytest.mark.parametrize("n", range(0, 19))
def test_field_and_block_count_follow_the_classification(n):
    rep = euclidean_rep(n)
    assert rep.size == 1 << (n // 2)
    assert rep.is_complex == (n % 8 not in (0, 1, 2))
    assert rep.blocks == (2 if n % 4 == 1 else 1)
