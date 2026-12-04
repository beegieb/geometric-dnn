from __future__ import annotations

import torch
from torch import Tensor, nn

from .blades import blade_norm_signs, grades
from .kernels import CayleyKernel, MatrixKernel, RealM4Kernel, RegularKernel

_KERNELS = {"cayley": CayleyKernel, "regular": RegularKernel, "matrix": MatrixKernel}


def pick_device() -> str:
    """Return the fastest available PyTorch device ('cuda', 'mps', or 'cpu')."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Algebra(nn.Module):
    """The Clifford algebra ``Cl(p, q)`` acting on tensors of shape ``(..., 2**(p+q))``.

    ``Algebra(n)`` defaults to Euclidean ``Cl(n, 0)``; pass ``q > 0`` for indefinite / spacetime
    signatures ``Cl(p, q)`` where ``p = n - q`` generators square to ``+1`` and ``q`` square to ``-1``
    (e.g. ``Algebra(4, q=1)`` is Minkowski ``Cl(3, 1)``, ``Algebra(4, q=3)`` is STA ``Cl(1, 3)``).
    """

    def __init__(self, n: int, kernel: str | None = None, q: int = 0):
        super().__init__()
        if q < 0 or q > n:
            raise ValueError(f"q must satisfy 0 <= q <= n, got q={q}, n={n}")
        self.n = n
        self.p = n - q
        self.q = q
        self.dim = 1 << n
        self.signature = (self.p, self.q, 0)

        if kernel is None:
            if q == 0:
                kernel = "matrix"
            elif (self.p, self.q) in ((3, 1), (2, 2)):
                kernel = "m4"
            else:
                kernel = "regular"
        if kernel not in (*_KERNELS, "m4"):
            raise ValueError(f"unknown kernel {kernel!r}; choose from {sorted((*_KERNELS, 'm4'))}")
        self.default_kernel = kernel

        init_kernels: dict[str, nn.Module] = {}
        if q == 0:
            init_kernels["matrix"] = MatrixKernel(n)
        elif (self.p, self.q) in ((3, 1), (2, 2)):
            init_kernels["m4"] = RealM4Kernel(self.p, self.q)
        else:
            init_kernels["regular"] = RegularKernel(n, q=q)
        self.kernels = nn.ModuleDict(init_kernels)

        g = torch.from_numpy(grades(n))
        self.register_buffer("grade", g, persistent=False)
        self.register_buffer("reverse_sign", (-1.0) ** (g * (g - 1) // 2), persistent=False)
        self.register_buffer("involute_sign", (-1.0) ** g, persistent=False)
        self.register_buffer("norm_signs", torch.from_numpy(blade_norm_signs(self.p, self.q)), persistent=False)

    @property
    def matrix(self) -> MatrixKernel:
        if self.q != 0:
            raise ValueError("MatrixKernel currently supports Euclidean Cl(n, 0) only")
        return self.kernels["matrix"]

    def kernel(self, name: str | None = None) -> nn.Module:
        name = name or self.default_kernel
        if name not in (*_KERNELS, "m4"):
            raise ValueError(f"unknown kernel {name!r}; choose from {sorted((*_KERNELS, 'm4'))}")
        if name not in self.kernels:
            if name == "matrix":
                if self.q != 0:
                    raise ValueError("MatrixKernel supports q=0 only")
                self.kernels[name] = MatrixKernel(self.n).to(self.grade.device)
            elif name == "m4":
                self.kernels[name] = RealM4Kernel(self.p, self.q).to(self.grade.device)
            else:
                self.kernels[name] = _KERNELS[name](self.n, q=self.q).to(self.grade.device)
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
        """Scalar part of ``a reverse(a)`` (indefinite Minkowski quadratic form when ``q > 0``)."""
        if self.q == 0:
            return a.square().sum(-1)
        return (a.square() * self.norm_signs.to(a.dtype)).sum(-1)

    def exp(self, a: Tensor) -> Tensor:
        """Exponential series of a multivector. For a bivector the result is a rotor / boost."""
        if self.q == 0:
            k = self.matrix
            return k.from_matrix(k.exp(k.to_matrix(a)))
        if (self.p, self.q) in ((3, 1), (2, 2)):
            k = self.kernel("m4")
            return k.from_matrix(torch.matrix_exp(k.to_matrix(a)))
        # General fallback via left-multiplication matrix exponential acting on scalar 1.
        rk = self.kernel("regular")
        L = rk.left_matrix(a)
        e0 = a.new_zeros(*a.shape[:-1], self.dim, 1)
        e0[..., 0, 0] = 1.0
        return (torch.matrix_exp(L) @ e0).squeeze(-1)

    def sandwich(self, r: Tensor, x: Tensor) -> Tensor:
        """``r x reverse(r)``; a rotation or Lorentz boost of x when r is a unit rotor/boost."""
        if self.q == 0:
            k = self.matrix
            mr = k.to_matrix(r)
            return k.from_matrix(k.matmul(k.matmul(mr, k.to_matrix(x)), k.adjoint(mr)))
        return self.gp(self.gp(r, x), self.reverse(r))
