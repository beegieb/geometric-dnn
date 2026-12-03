"""Three interchangeable kernels for the geometric product in Cl(n, 0).

All take multivectors as tensors of shape (..., 2**n) in bitmask blade order, broadcast over
the leading axes, and return the same layout.

    CayleyKernel    dense 2**n x 2**n x 2**n structure tensor; the textbook reference
    RegularKernel   left-multiplication matrices; 4**n work and memory per product
    MatrixKernel    change of basis to 2**(n//2)-sized matrices, where the product is matmul;
                    8**(n/2) work per product
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from .blades import popcount, reorder_sign
from .pauli import euclidean_rep


class CayleyKernel(nn.Module):
    MAX_N = 8

    def __init__(self, n: int):
        super().__init__()
        if n < 0 or n > self.MAX_N:
            raise ValueError(f"the dense Cayley tensor requires 0 <= n <= {self.MAX_N}")
        dim = 1 << n
        i, j = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
        table = np.zeros((dim, dim, dim), dtype=np.float32)
        table[i, j, i ^ j] = reorder_sign(i, j)
        self.register_buffer("table", torch.from_numpy(table), persistent=False)

    def product(self, a: Tensor, b: Tensor) -> Tensor:
        return torch.einsum("...i,ijk,...j->...k", a, self.table.to(a.dtype), b)


class RegularKernel(nn.Module):
    MAX_N = 12

    def __init__(self, n: int):
        super().__init__()
        if n < 0 or n > self.MAX_N:
            raise ValueError(f"left-multiplication tables require 0 <= n <= {self.MAX_N}")
        self.dim = dim = 1 << n
        k = np.arange(dim)
        xor = k[:, None] ^ k[None, :]
        sign = reorder_sign(xor, k[None, :]).astype(np.float32)  # e_{k^j} e_j = sign[k, j] e_k
        self.register_buffer("xor", torch.from_numpy(xor.reshape(-1)), persistent=False)
        self.register_buffer("sign", torch.from_numpy(sign), persistent=False)

    def left_matrix(self, a: Tensor) -> Tensor:
        """L of shape (..., 2**n, 2**n) with ``a b = L @ b`` for every multivector b."""
        dim = self.dim
        return a.index_select(-1, self.xor).unflatten(-1, (dim, dim)) * self.sign.to(a.dtype)

    def product(self, a: Tensor, b: Tensor) -> Tensor:
        return (self.left_matrix(a) @ b.unsqueeze(-1)).squeeze(-1)


class MatrixKernel(nn.Module):
    """Geometric product through a faithful matrix representation.

    The matrix form of a multivector has shape (..., components, size, size). ``components`` is
    the number of blocks, doubled when the representation is complex, in which case each block
    is stored as a (real part, imaginary part) pair. See ``pauli.py`` for which case applies.

    The change of basis costs one matmul with a Hadamard matrix plus fixed gathers: blade A maps
    to ``phase * X^x Z^z``, whose entries sit on the "XOR diagonal" r ^ c = x with values
    ``phase * (-1)**popcount(z & c)``, a Walsh-Hadamard transform over z.
    """

    def __init__(self, n: int):
        super().__init__()
        rep = euclidean_rep(n)
        self.n = n
        self.dim = dim = 1 << n
        self.size = size = rep.size
        self.blocks = rep.blocks
        self.is_complex = rep.is_complex
        self.components = rep.blocks * (2 if rep.is_complex else 1)

        slot = rep.x * size + rep.z  # Pauli string of every blade, as a flat (x, z) index
        feeders = np.argsort(slot, kind="stable").reshape(size * size, -1)  # blades per string

        real = np.array([1, 0, -1, 0])[rep.phase]  # (blocks, dim)
        if rep.is_complex:
            imag = np.array([0, 1, 0, -1])[rep.phase]
            parts = np.stack([real, imag], axis=1).reshape(-1, dim)
        else:
            parts = real
        parts = parts.astype(np.float32)  # (components, dim)

        c = np.arange(size)
        hadamard = (1 - 2 * (popcount(c[:, None] & c[None, :]) & 1)).astype(np.float32)
        # Entry (r, c) of the matrix is entry (r ^ c, c) of the XOR-diagonal layout, and back.
        xor_diagonal = ((c[:, None] ^ c[None, :]) * size + c[None, :]).reshape(-1)
        conj = np.tile([1.0, -1.0], rep.blocks) if rep.is_complex else np.ones(rep.blocks)

        # One or two blades feed each Pauli string; index the feeder first so that the forward
        # pass is a short loop of gathers. (An einsum over the feeder axis was 5x slower on MPS.)
        buffers = {
            "feeders": torch.from_numpy(np.ascontiguousarray(feeders.T)),  # (J, size^2)
            "forward_weight": torch.from_numpy(np.ascontiguousarray(parts[:, feeders].transpose(2, 0, 1))),
            "slot": torch.from_numpy(slot),
            "backward_weight": torch.from_numpy(parts / (rep.blocks * size)),  # includes 1/size of H^-1
            "hadamard": torch.from_numpy(hadamard),
            "xor_diagonal": torch.from_numpy(xor_diagonal),
            "conj": torch.tensor(conj, dtype=torch.float32).reshape(-1, 1, 1),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)

    def to_matrix(self, a: Tensor) -> Tensor:
        size = self.size
        weight = self.forward_weight.to(a.dtype)  # (J, components, size^2)
        coeff = a.index_select(-1, self.feeders[0]).unsqueeze(-2) * weight[0]
        for j in range(1, len(self.feeders)):
            coeff = coeff + a.index_select(-1, self.feeders[j]).unsqueeze(-2) * weight[j]
        diagonals = coeff.unflatten(-1, (size, size)) @ self.hadamard.to(a.dtype)
        return diagonals.flatten(-2).index_select(-1, self.xor_diagonal).unflatten(-1, (size, size))

    def from_matrix(self, m: Tensor) -> Tensor:
        """Inverse of ``to_matrix``. Matrices outside its image are projected onto it."""
        size = self.size
        diagonals = m.flatten(-2).index_select(-1, self.xor_diagonal).unflatten(-1, (size, size))
        coeff = diagonals @ self.hadamard.to(m.dtype)
        picked = coeff.flatten(-2).index_select(-1, self.slot)
        return (picked * self.backward_weight.to(m.dtype)).sum(-2)

    def _split(self, m: Tensor) -> tuple[Tensor, Tensor]:
        re, im = m.unflatten(-3, (self.blocks, 2)).unbind(-3)
        return re, im

    @staticmethod
    def _join(re: Tensor, im: Tensor) -> Tensor:
        return torch.stack([re, im], dim=-3).flatten(-4, -3)

    def matmul(self, a: Tensor, b: Tensor) -> Tensor:
        """Geometric product of two multivectors in matrix form."""
        if not self.is_complex:
            return a @ b
        ar, ai = self._split(a)
        br, bi = self._split(b)
        return self._join(ar @ br - ai @ bi, ar @ bi + ai @ br)

    def adjoint(self, m: Tensor) -> Tensor:
        """Reversion of a multivector in matrix form."""
        return m.transpose(-1, -2) * self.conj.to(m.dtype)

    def exp(self, m: Tensor) -> Tensor:
        """Exponential of a multivector in matrix form."""
        if not self.is_complex:
            return torch.linalg.matrix_exp(m)
        re, im = self._split(m)
        # A complex matrix A + iB acts on stacked (real, imaginary) parts as [[A, -B], [B, A]].
        stacked = torch.cat([torch.cat([re, -im], dim=-1), torch.cat([im, re], dim=-1)], dim=-2)
        out = torch.linalg.matrix_exp(stacked)
        return self._join(out[..., : self.size, : self.size], out[..., self.size :, : self.size])

    def product(self, a: Tensor, b: Tensor) -> Tensor:
        return self.from_matrix(self.matmul(self.to_matrix(a), self.to_matrix(b)))
