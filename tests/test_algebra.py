"""Algebraic identities that pin the product down as the Clifford product of Cl(n, 0)."""

import math

import pytest
import torch

from gdnn import Algebra

torch.manual_seed(0)
F64 = torch.float64
SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 9]


def rand(*shape):
    return torch.randn(*shape, dtype=F64)


def basis(alg, blade):
    out = torch.zeros(alg.dim, dtype=F64)
    out[blade] = 1.0
    return out


@pytest.mark.parametrize("n", SIZES)
def test_every_blade_is_the_ascending_product_of_its_generators(n):
    alg = Algebra(n)
    for blade in range(min(alg.dim, 128)):
        acc = basis(alg, 0)
        for i in range(n):
            if blade >> i & 1:
                acc = alg.gp(acc, basis(alg, 1 << i))
        assert torch.allclose(acc, basis(alg, blade), atol=1e-12)


@pytest.mark.parametrize("n", SIZES)
def test_generators_square_to_one_and_anticommute(n):
    alg = Algebra(n)
    gens = [basis(alg, 1 << i) for i in range(n)]
    for i, g in enumerate(gens):
        assert torch.allclose(alg.gp(g, g), basis(alg, 0), atol=1e-12)
        for h in gens[:i]:
            assert torch.allclose(alg.gp(g, h), -alg.gp(h, g), atol=1e-12)


@pytest.mark.parametrize("n", SIZES)
def test_product_is_associative(n):
    alg = Algebra(n)
    a, b, c = rand(alg.dim), rand(alg.dim), rand(alg.dim)
    assert torch.allclose(alg.gp(alg.gp(a, b), c), alg.gp(a, alg.gp(b, c)), atol=1e-8)


@pytest.mark.parametrize("n", SIZES)
def test_reverse_is_an_antiautomorphism_and_involute_an_automorphism(n):
    alg = Algebra(n)
    a, b = rand(alg.dim), rand(alg.dim)
    assert torch.allclose(alg.reverse(alg.gp(a, b)), alg.gp(alg.reverse(b), alg.reverse(a)), atol=1e-9)
    assert torch.allclose(alg.involute(alg.gp(a, b)), alg.gp(alg.involute(a), alg.involute(b)), atol=1e-9)


@pytest.mark.parametrize("n", SIZES)
def test_scalar_part_of_reversed_product_is_the_dot_product(n):
    alg = Algebra(n)
    a, b = rand(alg.dim), rand(alg.dim)
    assert torch.allclose(alg.gp(alg.reverse(a), b)[0], a @ b, atol=1e-9)
    assert torch.allclose(alg.norm_sq(a), alg.gp(alg.reverse(a), a)[0], atol=1e-9)


@pytest.mark.parametrize("n", SIZES)
def test_adjoint_in_matrix_form_is_reversion(n):
    alg = Algebra(n)
    a = rand(alg.dim)
    k = alg.matrix
    assert torch.allclose(k.adjoint(k.to_matrix(a)), k.to_matrix(alg.reverse(a)), atol=1e-10)


def test_grade_projections_partition_a_multivector():
    alg = Algebra(6)
    a = rand(alg.dim)
    parts = [alg.grade_project(a, k) for k in range(7)]
    assert torch.allclose(sum(parts), a)
    assert [int((p != 0).sum()) for p in parts] == [math.comb(6, k) for k in range(7)]
    assert torch.equal(alg.embed(a[alg.grade_indices(2)], 2), alg.grade_project(a, 2))


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_exp_of_a_simple_bivector_is_cos_plus_sin(n):
    alg = Algebra(n)
    theta = 0.7
    e12 = basis(alg, 0b11)
    expected = math.cos(theta) * basis(alg, 0) + math.sin(theta) * e12
    assert torch.allclose(alg.exp(theta * e12), expected, atol=1e-10)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_rotor_sandwich_rotates_in_the_plane_of_its_bivector(n):
    alg = Algebra(n)
    theta = 0.9
    rotor = alg.exp(-theta / 2 * basis(alg, 0b11))
    rotated = alg.sandwich(rotor, basis(alg, 0b01))
    expected = math.cos(theta) * basis(alg, 0b01) + math.sin(theta) * basis(alg, 0b10)
    assert torch.allclose(rotated, expected, atol=1e-10)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 9])
def test_exp_of_any_bivector_is_a_rotor(n):
    alg = Algebra(n)
    bivector = alg.embed(0.5 * rand(math.comb(n, 2)), 2)
    rotor = alg.exp(bivector)
    assert torch.allclose(alg.gp(rotor, alg.reverse(rotor)), basis(alg, 0), atol=1e-9)
    assert torch.allclose(alg.grade_project(rotor, *range(1, n + 1, 2)), torch.zeros_like(rotor), atol=1e-9)

    v, w = alg.embed(rand(n), 1), alg.embed(rand(n), 1)
    rv, rw = alg.sandwich(rotor, v), alg.sandwich(rotor, w)
    assert torch.allclose(alg.grade_project(rv, 1), rv, atol=1e-9)  # vectors stay vectors
    assert torch.allclose(alg.norm_sq(rv), alg.norm_sq(v), atol=1e-9)  # lengths are preserved
    assert torch.allclose(alg.sandwich(rotor, alg.gp(v, w)), alg.gp(rv, rw), atol=1e-9)


def test_unknown_kernel_and_negative_n_raise_value_error():
    from gdnn.kernels import CayleyKernel, RegularKernel

    alg = Algebra(3)
    with pytest.raises(ValueError):
        alg.kernel("bogus")
    with pytest.raises(ValueError):
        CayleyKernel(-1)
    with pytest.raises(ValueError):
        RegularKernel(-1)
