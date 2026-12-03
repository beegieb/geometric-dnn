from __future__ import annotations

import torch
from torch import Tensor, nn


class TwoSided(nn.Module):
    """``x -> sum_k a_k x b_k`` on multivectors in real matrix form (..., size, size).

    The weights a_k and b_k are stored in matrix form too, which is a free parametrisation only
    when every real matrix is a multivector: Cl(n, 0) with n = 0 or 2 (mod 8). In that basis the
    layer is a sum of ``terms`` Kronecker products, with ``2 * terms * size**2`` parameters.
    """

    def __init__(self, size: int, terms: int):
        super().__init__()
        std = (terms * size * size) ** -0.25  # output variance equals input variance at init
        self.left = nn.Parameter(torch.randn(terms, size, size) * std)
        self.right = nn.Parameter(torch.randn(terms, size, size) * std)

    def forward(self, x: Tensor) -> Tensor:
        terms, size = self.left.shape[0], self.left.shape[-1]
        ax = self.left.reshape(terms * size, size) @ x  # every a_k x, stacked along the rows
        ax = ax.unflatten(-2, (terms, size)).transpose(-3, -2).flatten(-2)  # (..., size, terms*size)
        return ax @ self.right.reshape(terms * size, size)
