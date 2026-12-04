from __future__ import annotations

import pytest
import torch

from gdnn.algebra import Algebra
from gdnn.layers import (
    CliffordLinear,
    CliffordProduct,
    CliffordSandwich,
    GradeNormGated,
    GradeRMSNorm,
    ScrambledLinear,
    ScrambledProduct,
)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("two_sided", [False, True])
def test_clifford_linear_matches_cayley_reference(n: int, two_sided: bool):
    torch.manual_seed(42 + n)
    alg = Algebra(n, kernel="cayley")
    in_h, out_h = 4, 3
    layer = CliffordLinear(in_h, out_h, n, bias=True, two_sided=two_sided)
    x = torch.randn(5, 2, in_h, 1 << n)

    y = layer(x)
    assert y.shape == (5, 2, out_h, 1 << n)

    # Reference via explicit Cayley product sum over input heads.
    ref = torch.zeros_like(y)
    for j in range(out_h):
        acc = torch.zeros_like(y[..., 0, :])
        for i in range(in_h):
            acc = acc + alg.gp(layer.weight[j, i], x[..., i, :])
            if two_sided:
                acc = acc + alg.gp(x[..., i, :], layer.right_weight[j, i])
        ref[..., j, :] = acc + layer.bias[j]

    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_flat_and_structured_shapes_and_batch_eq_heads(n: int):
    torch.manual_seed(7)
    dim = 1 << n
    in_h, out_h = dim, 5  # intentionally set batch == in_heads for flat input edge case
    for cls in (CliffordLinear, ScrambledLinear):
        layer = cls(in_h, out_h, n)
        x_struct = torch.randn(in_h, in_h, dim)
        x_flat = x_struct.reshape(in_h, in_h * dim)

        y_struct = layer(x_struct)
        y_flat = layer(x_flat)
        assert y_struct.shape == (in_h, out_h, dim)
        assert y_flat.shape == (in_h, out_h * dim)
        torch.testing.assert_close(y_flat, y_struct.reshape(in_h, out_h * dim), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_grade_layers_are_spin_equivariant(n: int):
    """GradeRMSNorm and GradeNormGated must commute with rotor sandwiching R x R~."""
    torch.manual_seed(123 + n)
    alg = Algebra(n)
    heads = 4
    x = torch.randn(6, heads, 1 << n)

    # Build a random unit rotor R = exp(B) from a pure bivector B.
    bivector = alg.grade_project(torch.randn(1, 1, 1 << n), 2)
    rotor = alg.exp(bivector)
    x_rot = alg.sandwich(rotor, x)

    for module in (GradeRMSNorm(heads, n), GradeNormGated(heads, n)):
        y_then_rot = alg.sandwich(rotor, module(x))
        rot_then_y = module(x_rot)
        torch.testing.assert_close(rot_then_y, y_then_rot, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_init_variance_preservation_and_param_matching(n: int):
    torch.manual_seed(0)
    in_h, out_h = 16, 16
    dim = 1 << n
    x = torch.randn(256, in_h, dim)

    cl = CliffordLinear(in_h, out_h, n, bias=False)
    sc = ScrambledLinear(in_h, out_h, n, bias=False, seed=3)
    assert sum(p.numel() for p in cl.parameters()) == sum(p.numel() for p in sc.parameters())

    for layer in (cl, sc, CliffordLinear(in_h, out_h, n, bias=False, two_sided=True)):
        y = layer(x)
        var = y.var().item()
        assert 0.5 < var < 2.0, f"unexpected output variance {var:.3f} for {layer}"

    a = torch.randn(256, in_h, dim)
    b = torch.randn(256, in_h, dim)
    for prod in (CliffordProduct(n), ScrambledProduct(n, seed=3), CliffordSandwich(n)):
        out = prod(a, b)
        var = out.var().item()
        assert 0.3 < var < 3.0, f"unexpected product variance {var:.3f} for {prod}"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_clifford_sandwich_matches_algebra_sandwich_for_unit_rotor(n: int):
    torch.manual_seed(55 + n)
    alg = Algebra(n)
    sw = CliffordSandwich(n)
    biv = alg.grade_project(torch.randn(4, 3, 1 << n), 2)
    rotor = alg.exp(biv)  # unit rotor: ||rotor||_2 == 1
    x = torch.randn(4, 3, 1 << n)
    got = sw(rotor, x)
    ref = alg.sandwich(rotor, x)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_scrambled_breaks_associativity():
    torch.manual_seed(99)
    n = 3
    dim = 1 << n
    cp = CliffordProduct(n)
    sp = ScrambledProduct(n, seed=1)
    a, b, c = torch.randn(16, 4, dim), torch.randn(16, 4, dim), torch.randn(16, 4, dim)

    # Clifford product is strictly associative; scrambled product is not.
    torch.testing.assert_close(cp(cp(a, b), c), cp(a, cp(b, c)), atol=1e-4, rtol=1e-4)
    diff = (sp(sp(a, b), c) - sp(a, sp(b, c))).abs().max().item()
    assert diff > 0.1


def test_gradients_flow_through_all_layers():
    torch.manual_seed(11)
    n, heads, dim = 3, 4, 8
    x = torch.randn(4, 5, heads, dim, requires_grad=True)
    net = torch.nn.Sequential(
        GradeRMSNorm(heads, n),
        CliffordLinear(heads, heads * 2, n, two_sided=True),
        GradeNormGated(heads * 2, n),
        CliffordLinear(heads * 2, heads, n),
    )
    loss = net(x).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
