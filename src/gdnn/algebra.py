from __future__ import annotations

import torch
from torch import Tensor, nn

from .blades import grades
from .kernels import CayleyKernel, MatrixKernel, RegularKernel

_KERNELS = {"cayley": CayleyKernel, "regular": RegularKernel, "matrix": MatrixKernel}


def pick_device() -> str:
    """Return the fastest available PyTorch device ('cuda', 'mps', or 'cpu')."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Algebra(nn.Module):
    """The Euclidean Clifford algebra Cl(n, 0) acting on tensors of shape (..., 2**n).

    Blade coefficients are stored in bitmask order (see ``blades.py``). The module holds only
    index and sign tables, so ``.to(device)`` moves everything it needs.
    """

    def __init__(self, n: int, kernel: str = "matrix"):
        super().__init__()
        if kernel not in _KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}; choose from {sorted(_KERNELS)}")
        self.n = n
        self.dim = 1 << n
        self.signature = (n, 0, 0)
        self.default_kernel = kernel
        self.kernels = nn.ModuleDict({"matrix": MatrixKernel(n)})

        g = torch.from_numpy(grades(n))
        self.register_buffer("grade", g, persistent=False)
        self.register_buffer("reverse_sign", (-1.0) ** (g * (g - 1) // 2), persistent=False)
        self.register_buffer("involute_sign", (-1.0) ** g, persistent=False)

    @property
    def matrix(self) -> MatrixKernel:
        return self.kernels["matrix"]

    def kernel(self, name: str | None = None) -> nn.Module:
        name = name or self.default_kernel
        if name not in _KERNELS:
            raise ValueError(f"unknown kernel {name!r}; choose from {sorted(_KERNELS)}")
        if name not in self.kernels:
            self.kernels[name] = _KERNELS[name](self.n).to(self.grade.device)
        return self.kernels[name]

    def gp(self, a: Tensor, b: Tensor, kernel: str | None = None) -> Tensor:
        """Geometric product a b."""
        return self.kernel(kernel).product(a, b)

    def reverse(self, a: Tensor) -> Tensor:
        """Reverses the order of the generators in every blade."""
        return a * self.reverse_sign.to(a.dtype)

    def involute(self, a: Tensor) -> Tensor:
        """Grade involution: negates every generator."""
        return a * self.involute_sign.to(a.dtype)

    def grade_indices(self, k: int) -> Tensor:
        """Positions of the grade-k blades, ascending."""
        return (self.grade == k).nonzero().squeeze(-1)

    def grade_project(self, a: Tensor, *ks: int) -> Tensor:
        """Keeps the listed grades and zeroes the rest."""
        keep = torch.zeros_like(self.grade, dtype=torch.bool)
        for k in ks:
            keep |= self.grade == k
        return a * keep.to(a.dtype)

    def embed(self, coefficients: Tensor, k: int) -> Tensor:
        """Multivector whose grade-k part is ``coefficients`` (..., C(n, k)) and the rest zero."""
        out = coefficients.new_zeros(*coefficients.shape[:-1], self.dim)
        return out.index_copy(-1, self.grade_indices(k), coefficients)

    def norm_sq(self, a: Tensor) -> Tensor:
        """Scalar part of ``reverse(a) a``, which in Cl(n, 0) is the sum of squared coefficients."""
        return a.square().sum(-1)

    def exp(self, a: Tensor) -> Tensor:
        """Exponential series of a multivector. For a bivector the result is a rotor."""
        k = self.matrix
        return k.from_matrix(k.exp(k.to_matrix(a)))

    def sandwich(self, r: Tensor, x: Tensor) -> Tensor:
        """``r x reverse(r)``; a rotation of x when r is a rotor."""
        k = self.matrix
        mr = k.to_matrix(r)
        return k.from_matrix(k.matmul(k.matmul(mr, k.to_matrix(x)), k.adjoint(mr)))
