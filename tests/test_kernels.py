"""The three kernels compute the same product, and the matrix form is a faithful homomorphism."""

import pytest
import torch

from gdnn import Algebra

torch.manual_seed(0)
F64 = torch.float64


def rand(*shape):
    return torch.randn(*shape, dtype=F64)


@pytest.mark.parametrize("n", range(0, 9))
def test_all_kernels_agree(n):
    alg = Algebra(n)
    a, b = rand(4, alg.dim), rand(4, alg.dim)
    reference = alg.gp(a, b, kernel="cayley")
    assert torch.allclose(alg.gp(a, b, kernel="regular"), reference, atol=1e-10)
    assert torch.allclose(alg.gp(a, b, kernel="matrix"), reference, atol=1e-10)


@pytest.mark.parametrize("n", [9, 10, 11])
def test_matrix_kernel_agrees_with_regular_kernel(n):
    alg = Algebra(n)
    a, b = rand(2, alg.dim), rand(2, alg.dim)
    assert torch.allclose(alg.gp(a, b, kernel="matrix"), alg.gp(a, b, kernel="regular"), atol=1e-9)


@pytest.mark.parametrize("n", range(0, 15))
def test_matrix_form_round_trips(n):
    k = Algebra(n).matrix
    a = rand(3, 1 << n)
    m = k.to_matrix(a)
    assert m.shape == (3, k.components, k.size, k.size)
    assert torch.allclose(k.from_matrix(m), a, atol=1e-10)


@pytest.mark.parametrize("n", range(0, 15))
def test_change_of_basis_preserves_norm_up_to_scale(n):
    k = Algebra(n).matrix
    a = rand(3, 1 << n)
    scale = k.size * k.blocks
    assert torch.allclose(k.to_matrix(a).square().sum((-1, -2, -3)), scale * a.square().sum(-1))


@pytest.mark.parametrize("n", [12, 13, 14])
def test_matrix_kernel_is_associative_beyond_reference_sizes(n):
    alg = Algebra(n)
    a, b, c = rand(alg.dim), rand(alg.dim), rand(alg.dim)
    left = alg.gp(alg.gp(a, b), c)
    right = alg.gp(a, alg.gp(b, c))
    assert torch.allclose(left, right, rtol=1e-9, atol=1e-6 * left.abs().max().item())


@pytest.mark.parametrize("n", [12, 13, 14])
def test_matrix_kernel_generator_relations_beyond_reference_sizes(n):
    alg = Algebra(n)
    gens = torch.eye(alg.dim, dtype=F64)[[1 << i for i in range(n)]]
    products = alg.gp(gens[:, None], gens[None, :])  # (n, n, dim)
    anticommutator = products + products.transpose(0, 1)
    expected = torch.zeros_like(anticommutator)
    expected[range(n), range(n), 0] = 2.0  # e_i e_j + e_j e_i = 2 delta_ij
    assert torch.allclose(anticommutator, expected, atol=1e-10)
    # e_i e_j with i < j is the blade with both bits set, coefficient +1
    for i, j in [(0, 1), (0, n - 1), (n - 2, n - 1)]:
        blade = torch.zeros(alg.dim, dtype=F64)
        blade[(1 << i) | (1 << j)] = 1.0
        assert torch.allclose(products[i, j], blade, atol=1e-10)


def test_product_broadcasts_over_leading_axes():
    alg = Algebra(5)
    a, b = rand(3, 1, alg.dim), rand(4, alg.dim)
    for kernel in ("cayley", "regular", "matrix"):
        out = alg.gp(a, b, kernel=kernel)
        assert out.shape == (3, 4, alg.dim)
        assert torch.allclose(out[2, 1], alg.gp(a[2, 0], b[1], kernel="cayley"), atol=1e-10)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_matrix_kernel_gradients(n):
    alg = Algebra(n)
    a = rand(2, alg.dim).requires_grad_()
    b = rand(2, alg.dim).requires_grad_()
    assert torch.autograd.gradcheck(lambda x, y: alg.gp(x, y), (a, b))


@pytest.mark.parametrize("n", [4, 5, 8, 9, 10])
def test_float32_on_accelerator_matches_float64_on_cpu(n):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    if device is None:
        pytest.skip("no accelerator")
    cpu = Algebra(n)
    acc = Algebra(n).to(device)
    a, b = rand(8, cpu.dim), rand(8, cpu.dim)
    expected = cpu.gp(a, b)
    got = acc.gp(a.float().to(device), b.float().to(device)).cpu().double()
    assert torch.allclose(got, expected, rtol=1e-3, atol=1e-3 * expected.abs().max().item())
