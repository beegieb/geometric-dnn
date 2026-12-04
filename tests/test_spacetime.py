from __future__ import annotations

import math

import pytest
import torch

from gdnn.algebra import Algebra
from gdnn.kernels import CayleyKernel, RealM4Kernel, RegularKernel
from gdnn.layers import CliffordLinear, CliffordProduct, CliffordSandwich
from gdnn.probes import spacetime_metrics


@pytest.mark.parametrize("p,q", [(3, 1), (1, 3), (2, 2), (4, 0), (2, 1), (1, 1)])
def test_generators_signature_and_associativity(p: int, q: int):
    n = p + q
    alg = Algebra(n, q=q)
    dim = 1 << n

    # Check e_i^2 = +1 for i < p, -1 for i >= p, and e_i e_j = -e_j e_i for i != j.
    gens = []
    for i in range(n):
        e = torch.zeros(dim)
        e[1 << i] = 1.0
        gens.append(e)
        sq = alg.gp(e, e)
        expected = 1.0 if i < p else -1.0
        assert abs(sq[0].item() - expected) < 1e-5
        assert sq[1:].abs().max().item() < 1e-5

    for i in range(n):
        for j in range(i + 1, n):
            torch.testing.assert_close(alg.gp(gens[i], gens[j]), -alg.gp(gens[j], gens[i]), atol=1e-5, rtol=1e-5)

    # Check associativity and exact agreement across Cayley, Regular, and (when applicable) M4 kernels.
    torch.manual_seed(10 * p + q)
    a, b, c = torch.randn(8, dim), torch.randn(8, dim), torch.randn(8, dim)
    torch.testing.assert_close(alg.gp(alg.gp(a, b), c), alg.gp(a, alg.gp(b, c)), atol=1e-4, rtol=1e-4)

    cayley = CayleyKernel(n, q=q).product(a, b)
    regular = RegularKernel(n, q=q).product(a, b)
    torch.testing.assert_close(alg.gp(a, b), cayley, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(regular, cayley, atol=1e-4, rtol=1e-4)

    if (p, q) in ((3, 1), (2, 2)):
        m4 = RealM4Kernel(p, q)
        torch.testing.assert_close(m4.product(a, b), cayley, atol=1e-4, rtol=1e-4)


def test_minkowski_lorentz_boost_preserves_spacetime_interval_and_lightcone():
    """In Cl(3, 1), a boost rotor R = exp(eta/2 * e1 e4) preserves x^2 + y^2 + z^2 - t^2."""
    alg = Algebra(4, q=1)
    # Build boost bivector B = (eta / 2) e1 e4 (bitmask 0b1001 = 9); note (e1 e4)^2 = +1!
    eta = 0.7
    biv = torch.zeros(1, 16)
    biv[0, 0b1001] = 0.5 * eta
    rotor = alg.exp(biv)

    # Verify R * reverse(R) == 1 (hyperbolic identity cosh^2 - sinh^2 = 1).
    rr = alg.gp(rotor, alg.reverse(rotor))
    assert abs(rr[0, 0].item() - 1.0) < 1e-5
    assert rr[0, 1:].abs().max().item() < 1e-5

    # Test spacelike, timelike, and exact null (light-cone) grade-1 vectors.
    vecs = alg.embed(
        torch.tensor(
            [
                [2.0, 0.5, -0.3, 0.4],  # spacelike (v^2 > 0)
                [0.2, 0.1, 0.0, 1.5],   # timelike (v^2 < 0)
                [1.0, 0.0, 0.0, 1.0],   # null light-cone (v^2 == 0)
            ]
        ),
        k=1,
    )
    before = alg.norm_sq(vecs)
    boosted = alg.sandwich(rotor, vecs)
    after = alg.norm_sq(boosted)

    # Boosted vectors stay pure grade-1 and preserve the Minkowski interval exactly!
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(boosted, alg.grade_project(boosted, 1), atol=1e-4, rtol=1e-4)
    assert abs(after[2].item()) < 1e-5  # null vector stays on light cone

    # Check exact hyperbolic Lorentz transformation on (x=1, t=1): x' = e^eta, t' = e^eta (or e^-eta).
    x_new, t_new = boosted[2, 1].item(), boosted[2, 8].item()
    assert abs(abs(x_new) - abs(t_new)) < 1e-4
    assert abs(abs(x_new) - math.exp(eta)) < 1e-4 or abs(abs(x_new) - math.exp(-eta)) < 1e-4


@pytest.mark.parametrize("p,q", [(3, 1), (1, 3), (2, 2)])
def test_spacetime_layers_match_cayley_and_handle_null_vectors(p: int, q: int):
    n = p + q
    alg = Algebra(n, q=q)
    torch.manual_seed(7)

    # CliffordLinear
    lin = CliffordLinear(3, 2, n, q=q, two_sided=True)
    x = torch.randn(4, 3, 16)
    y = lin(x)
    ref = torch.zeros_like(y)
    for j in range(2):
        acc = torch.zeros_like(y[..., 0, :])
        for i in range(3):
            acc = acc + alg.gp(lin.weight[j, i], x[..., i, :]) + alg.gp(x[..., i, :], lin.right_weight[j, i])
        ref[..., j, :] = acc + lin.bias[j]
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-4)

    # CliffordProduct & CliffordSandwich (including exact null input vector!)
    cp = CliffordProduct(n, q=q)
    sw = CliffordSandwich(n, q=q)
    a, b = torch.randn(6, 4, 16), torch.randn(6, 4, 16)
    torch.testing.assert_close(cp(a, b) * 4.0, alg.gp(a, b), atol=1e-4, rtol=1e-4)

    null_u = torch.zeros(2, 4, 16)
    null_u[..., 1] = 1.0  # e1 (+1)
    null_u[..., 1 << (n - 1)] = 1.0  # e4 (-1) -> Minkowski norm_sq == 0!
    out = sw(null_u, b[:2])
    assert torch.isfinite(out).all()


def test_spacetime_probe_metrics_exact_cases():
    # Pure timelike vector e4 and pure boost bivector e1e4 in Cl(3, 1)
    x = torch.zeros(2, 16)
    x[0, 8] = 1.0   # e4 (time)
    x[0, 9] = 1.0   # e1 e4 (boost)
    x[1, 1] = 1.0   # e1 (space)
    x[1, 8] = 1.0   # + e4 -> exact null light-cone vector!
    x[1, 3] = 1.0   # e1 e2 (spatial rotation)
    m0 = spacetime_metrics(x[:1], 3, 1)
    assert m0["timelike_axis_energy"] == pytest.approx(1.0)
    assert m0["timelike_vector_frac"] == pytest.approx(1.0)
    assert m0["boost_bivector_frac"] == pytest.approx(1.0)
    m1 = spacetime_metrics(x[1:], 3, 1)
    assert m1["mean_null_proximity"] == pytest.approx(1.0)
    assert m1["boost_bivector_frac"] == pytest.approx(0.0)
