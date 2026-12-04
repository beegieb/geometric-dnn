from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blades import grades, metric_sign, neg_mask_for, reorder_sign
from .kernels import MatrixKernel, RealM4Kernel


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


def _left_matmul_blocks(
    m_w: Tensor, m_x: Tensor, blocks: int, is_complex: bool, size: int
) -> Tensor:
    """Computes ``sum_i W_{j, i} @ X_{b, i}`` in faithful matrix form via 2D GEMMs.

    m_w: (H_out, H_in, components, s, s)
    m_x: (B, H_in, components, s, s)
    returns: (B, H_out, components, s, s)
    """
    h_out, h_in = m_w.shape[0], m_w.shape[1]
    batch = m_x.shape[0]
    s = size

    def _real_left(w: Tensor, x: Tensor) -> Tensor:
        # w: (H_out, H_in, s_r, s_k), x: (B, H_in, s_k, s_c)
        # Y[b, j, r, c] = sum_{i, k} X[b, i, k, c] * W[j, i, r, k]
        w_2d = w.permute(0, 2, 1, 3).reshape(h_out * s, h_in * s)
        x_2d = x.permute(0, 3, 1, 2).reshape(batch * s, h_in * s)
        y_2d = x_2d @ w_2d.T  # (B * s_c, H_out * s_r)
        return y_2d.reshape(batch, s, h_out, s).permute(0, 2, 3, 1)

    if not is_complex:
        if blocks == 1:
            return _real_left(m_w[:, :, 0], m_x[:, :, 0]).unsqueeze(2)
        outs = [_real_left(m_w[:, :, b], m_x[:, :, b]) for b in range(blocks)]
        return torch.stack(outs, dim=2)

    outs: list[Tensor] = []
    for b in range(blocks):
        wr, wi = m_w[:, :, 2 * b], m_w[:, :, 2 * b + 1]
        xr, xi = m_x[:, :, 2 * b], m_x[:, :, 2 * b + 1]
        outs.append(_real_left(wr, xr) - _real_left(wi, xi))
        outs.append(_real_left(wr, xi) + _real_left(wi, xr))
    return torch.stack(outs, dim=2)


def _right_matmul_blocks(
    m_r: Tensor, m_x: Tensor, blocks: int, is_complex: bool, size: int
) -> Tensor:
    """Computes ``sum_i X_{b, i} @ R_{j, i}`` in faithful matrix form via 2D GEMMs.

    m_r: (H_out, H_in, components, s, s)
    m_x: (B, H_in, components, s, s)
    returns: (B, H_out, components, s, s)
    """
    h_out, h_in = m_r.shape[0], m_r.shape[1]
    batch = m_x.shape[0]
    s = size

    def _real_right(r: Tensor, x: Tensor) -> Tensor:
        # r: (H_out, H_in, s_k, s_c), x: (B, H_in, s_r, s_k)
        # Y[b, j, r, c] = sum_{i, k} X[b, i, r, k] * R[j, i, k, c]
        r_2d = r.permute(0, 3, 1, 2).reshape(h_out * s, h_in * s)
        x_2d = x.permute(0, 2, 1, 3).reshape(batch * s, h_in * s)
        y_2d = x_2d @ r_2d.T  # (B * s_r, H_out * s_c)
        return y_2d.reshape(batch, s, h_out, s).permute(0, 2, 1, 3)

    if not is_complex:
        if blocks == 1:
            return _real_right(m_r[:, :, 0], m_x[:, :, 0]).unsqueeze(2)
        outs = [_real_right(m_r[:, :, b], m_x[:, :, b]) for b in range(blocks)]
        return torch.stack(outs, dim=2)

    outs: list[Tensor] = []
    for b in range(blocks):
        rr, ri = m_r[:, :, 2 * b], m_r[:, :, 2 * b + 1]
        xr, xi = m_x[:, :, 2 * b], m_x[:, :, 2 * b + 1]
        outs.append(_real_right(rr, xr) - _real_right(ri, xi))
        outs.append(_real_right(ri, xr) + _real_right(rr, xi))
    return torch.stack(outs, dim=2)


def _parse_heads(x: Tensor, heads: int, dim: int) -> tuple[Tensor, tuple[int, ...], bool]:
    """Accepts ``(..., heads, dim)`` or flat ``(..., heads * dim)``; returns ``(x_h, lead_shape, is_flat)``."""
    if x.ndim >= 2 and x.shape[-2:] == (heads, dim):
        return x, x.shape[:-2], False
    if x.ndim >= 1 and x.shape[-1] == heads * dim:
        lead = x.shape[:-1]
        return x.reshape(*lead, heads, dim), lead, True
    raise ValueError(
        f"expected shape (..., {heads}, {dim}) or (..., {heads * dim}), got {tuple(x.shape)}"
    )


class CliffordLinear(nn.Module):
    """Multi-head Clifford linear layer on ``Cl(n, 0)^H``.

    Computes ``y_j = sum_i W_{j, i} x_i + b_j`` (or ``sum_i (W_{j, i} x_i + x_i R_{j, i}) + b_j``
    when ``two_sided=True``) where each weight and activation channel is a multivector in
    ``Cl(n, 0)`` of dimension ``2**n``.

    Input shape: ``(..., in_heads, 2**n)`` or flat ``(..., in_heads * 2**n)``.
    Output has the same rank as input (head-structured or flat).
    """

    def __init__(
        self,
        in_heads: int,
        out_heads: int,
        n: int,
        bias: bool = True,
        two_sided: bool = False,
        q: int = 0,
    ):
        super().__init__()
        if q < 0 or q > n:
            raise ValueError(f"q must satisfy 0 <= q <= n, got q={q}, n={n}")
        self.in_heads = in_heads
        self.out_heads = out_heads
        self.n = n
        self.p = n - q
        self.q = q
        self.dim = dim = 1 << n
        self.two_sided = two_sided
        self._use_regular = n <= 4 or q > 0

        if self._use_regular:
            k = np.arange(dim)
            xor = k[:, None] ^ k[None, :]
            mask = neg_mask_for(self.p, q)
            left_sign = metric_sign(xor, k[None, :], mask).astype(np.float32)
            self.register_buffer("xor", torch.from_numpy(xor.reshape(-1)), persistent=False)
            self.register_buffer("left_sign", torch.from_numpy(left_sign), persistent=False)
            if two_sided:
                right_sign = metric_sign(k[None, :], xor, mask).astype(np.float32)
                self.register_buffer("right_sign", torch.from_numpy(right_sign), persistent=False)
            self.kernel = None
        else:
            self.kernel = MatrixKernel(n)
        fan_in = in_heads * self.dim * (2 if two_sided else 1)
        std = fan_in**-0.5

        self.weight = nn.Parameter(torch.randn(out_heads, in_heads, self.dim) * std)
        if two_sided:
            self.right_weight = nn.Parameter(torch.randn(out_heads, in_heads, self.dim) * std)
        else:
            self.register_parameter("right_weight", None)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_heads, self.dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        x_h, lead_shape, flat_input = _parse_heads(x, self.in_heads, self.dim)
        if self._use_regular:
            dim = self.dim
            dtype = self.weight.dtype
            blocks = self.weight.index_select(-1, self.xor).unflatten(-1, (dim, dim)) * self.left_sign.to(dtype)
            if self.right_weight is not None:
                r_blocks = (
                    self.right_weight.index_select(-1, self.xor).unflatten(-1, (dim, dim))
                    * self.right_sign.to(dtype)
                )
                blocks = blocks + r_blocks
            w_eff = blocks.permute(0, 2, 1, 3).reshape(self.out_heads * dim, self.in_heads * dim)
            b_eff = self.bias.reshape(-1) if self.bias is not None else None
            y_flat = F.linear(x_h.reshape(-1, self.in_heads * dim), w_eff, b_eff)
            if flat_input:
                return y_flat.reshape(*lead_shape, self.out_heads * dim)
            return y_flat.reshape(*lead_shape, self.out_heads, dim)

        x_h = x_h.reshape(-1, self.in_heads, self.dim)
        k = self.kernel
        m_x = k.to_matrix(x_h)
        m_w = k.to_matrix(self.weight)
        m_y = _left_matmul_blocks(m_w, m_x, k.blocks, k.is_complex, k.size)
        if self.right_weight is not None:
            m_r = k.to_matrix(self.right_weight)
            m_y = m_y + _right_matmul_blocks(m_r, m_x, k.blocks, k.is_complex, k.size)

        y_h = k.from_matrix(m_y)
        if self.bias is not None:
            y_h = y_h + self.bias

        if flat_input:
            return y_h.reshape(*lead_shape, self.out_heads * self.dim)
        return y_h.reshape(*lead_shape, self.out_heads, self.dim)


class ScrambledLinear(nn.Module):
    """Parameter-, width-, and fan-in-matched non-associative control for ``CliffordLinear``.

    Uses the exact same ``(out_heads, in_heads, 2**n)`` weight-sharing pattern as ``CliffordLinear``
    (each ``2**n x 2**n`` block ties entries along XOR diagonals), but replaces the Clifford Cayley
    signs with fixed independent random ``+-1`` signs so associativity and grade structure are broken.
    """

    def __init__(
        self,
        in_heads: int,
        out_heads: int,
        n: int,
        bias: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.in_heads = in_heads
        self.out_heads = out_heads
        self.n = n
        self.dim = dim = 1 << n

        k = np.arange(dim)
        xor = (k[:, None] ^ k[None, :]).reshape(-1)
        rng = np.random.default_rng(seed + 10_007 * n + 31 * in_heads + 17 * out_heads)
        sign = rng.choice([-1.0, 1.0], size=(dim, dim)).astype(np.float32)

        self.register_buffer("xor", torch.from_numpy(xor), persistent=True)
        self.register_buffer("sign", torch.from_numpy(sign), persistent=True)

        std = (in_heads * dim) ** -0.5
        self.weight = nn.Parameter(torch.randn(out_heads, in_heads, dim) * std)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_heads, dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: Tensor) -> Tensor:
        dim = self.dim
        x_h, lead_shape, flat_input = _parse_heads(x, self.in_heads, dim)
        x_flat = x_h.reshape(-1, self.in_heads * dim)

        # Materialise the weight-tied (out_heads * dim, in_heads * dim) matrix once per batch.
        blocks = self.weight.index_select(-1, self.xor).unflatten(-1, (dim, dim))
        blocks = blocks * self.sign.to(self.weight.dtype)
        w_eff = blocks.permute(0, 2, 1, 3).reshape(self.out_heads * dim, self.in_heads * dim)
        b_eff = self.bias.reshape(-1) if self.bias is not None else None
        y_flat = F.linear(x_flat, w_eff, b_eff)

        if flat_input:
            return y_flat.reshape(*lead_shape, self.out_heads * dim)
        return y_flat.reshape(*lead_shape, self.out_heads, dim)


class GradeRMSNorm(nn.Module):
    """O(n)-covariant multivector RMS normalisation with one learned scale per grade per head.

    Normalises each head by its overall multivector RMS and multiplies all blades of grade ``k``
    in head ``h`` by a shared scalar ``weight[h, k]``.
    """

    def __init__(self, heads: int, n: int, eps: float = 1e-6):
        super().__init__()
        if n < 1:
            raise ValueError("GradeNormGated requires n >= 1")
        self.heads = heads
        self.n = n
        self.dim = 1 << n
        self.eps = eps

        g = torch.from_numpy(grades(n))
        self.register_buffer("grade", g, persistent=False)
        self.weight = nn.Parameter(torch.ones(heads, n + 1))

    def forward(self, x: Tensor) -> Tensor:
        x_h, lead_shape, flat_input = _parse_heads(x, self.heads, self.dim)

        rms = torch.rsqrt(x_h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = self.weight.index_select(-1, self.grade)  # (heads, dim)
        y_h = x_h * rms * scale

        if flat_input:
            return y_h.reshape(*lead_shape, self.heads * self.dim)
        return y_h


class GradeNormGated(nn.Module):
    """O(n)-covariant multivector nonlinearity on ``Cl(n, 0)^H``.

    - Grade 0 (scalar): ``GELU(s)``.
    - Grade ``k >= 1``: scales the grade-``k`` subspace by
      ``sigmoid(alpha[h, k] * rms_k + beta[h, k] * s + bias[h, k])``,
      preserving every blade's direction within its grade while allowing norm- and scalar-based gating.
    """

    def __init__(self, heads: int, n: int, eps: float = 1e-6):
        super().__init__()
        if n < 1:
            raise ValueError("GradeNormGated requires n >= 1")
        self.heads = heads
        self.n = n
        self.dim = 1 << n
        self.eps = eps

        g = grades(n)
        # Mask matrix M[k, b] = 1 / C(n, k) if grade(b) == k else 0, for k = 1..n.
        grade_masks = np.zeros((n, self.dim), dtype=np.float32)
        for k in range(1, n + 1):
            mask = (g == k).astype(np.float32)
            grade_masks[k - 1] = mask / max(mask.sum(), 1.0)

        self.register_buffer("grade", torch.from_numpy(g), persistent=False)
        self.register_buffer("grade_mean_mask", torch.from_numpy(grade_masks), persistent=False)

        # Initialise gates near ~0.73 with mild norm sensitivity so early signal flows cleanly.
        self.alpha = nn.Parameter(torch.full((heads, n), 0.5))
        self.beta = nn.Parameter(torch.zeros(heads, n))
        self.bias = nn.Parameter(torch.full((heads, n), 0.5))

    def forward(self, x: Tensor) -> Tensor:
        x_h, lead_shape, flat_input = _parse_heads(x, self.heads, self.dim)

        scalar = x_h[..., :1]  # (..., H, 1)
        # Grade RMS for k = 1..n: shape (..., H, n)
        sq_means = x_h.pow(2) @ self.grade_mean_mask.to(x.dtype).T
        grade_rms = torch.sqrt(sq_means + self.eps)

        gates = torch.sigmoid(self.alpha * grade_rms + self.beta * scalar + self.bias)  # (..., H, n)
        # Prepend dummy slot 0 so indexing by self.grade maps grade k>=1 to gates[..., k-1].
        pad_gates = torch.cat([torch.ones_like(scalar), gates], dim=-1)  # (..., H, n + 1)
        blade_gates = pad_gates.index_select(-1, self.grade)  # (..., H, dim)

        y_h = x_h * blade_gates
        y_scalar = F.gelu(scalar)
        y_h = torch.cat([y_scalar, y_h[..., 1:]], dim=-1)

        if flat_input:
            return y_h.reshape(*lead_shape, self.heads * self.dim)
        return y_h


def _gp_cl3(a: Tensor, b: Tensor) -> Tensor:
    """Fused Cl(3, 0) geometric product via the exact Pauli isomorphism Cl(3, 0) ≅ M_2(C).

    Avoids allocating an (..., 8, 8) left-multiplication matrix; 3x faster on MPS/CUDA.
    """
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(-1)
    b0, b1, b2, b3, b4, b5, b6, b7 = b.unbind(-1)
    ar00, ai00 = a0 + a4, a7 + a3
    ar01, ai01 = a1 - a5, a6 - a2
    ar10, ai10 = a1 + a5, a2 + a6
    ar11, ai11 = a0 - a4, a7 - a3
    br00, bi00 = b0 + b4, b7 + b3
    br01, bi01 = b1 - b5, b6 - b2
    br10, bi10 = b1 + b5, b2 + b6
    br11, bi11 = b0 - b4, b7 - b3
    cr00 = ar00 * br00 - ai00 * bi00 + ar01 * br10 - ai01 * bi10
    ci00 = ar00 * bi00 + ai00 * br00 + ar01 * bi10 + ai01 * br10
    cr01 = ar00 * br01 - ai00 * bi01 + ar01 * br11 - ai01 * bi11
    ci01 = ar00 * bi01 + ai00 * br01 + ar01 * bi11 + ai01 * br11
    cr10 = ar10 * br00 - ai10 * bi00 + ar11 * br10 - ai11 * bi10
    ci10 = ar10 * bi00 + ai10 * br00 + ar11 * bi10 + ai11 * br10
    cr11 = ar10 * br01 - ai10 * bi01 + ar11 * br11 - ai11 * bi11
    ci11 = ar10 * bi01 + ai10 * br01 + ar11 * bi11 + ai11 * br11
    return 0.5 * torch.stack(
        [
            cr00 + cr11,
            cr01 + cr10,
            ci10 - ci01,
            ci00 - ci11,
            cr00 - cr11,
            cr10 - cr01,
            ci01 + ci10,
            ci00 + ci11,
        ],
        dim=-1,
    )


class CliffordProduct(nn.Module):
    """Head-wise geometric product ``(a, b) -> (a b) / sqrt(2**n)`` in ``Cl(p, q)^H`` (``p = n - q``).

    Uses fast specialised paths:
    - ``Cl(3, 0)``: fused ``M_2(C)`` Pauli isomorphism (``_gp_cl3``)
    - ``Cl(3, 1)`` & ``Cl(2, 2)``: exact zero-redundancy ``M_4(R)`` matmul (``RealM4Kernel``)
    - other ``n <= 4`` or ``q > 0``: regular left-multiplication table
    - ``n >= 5, q == 0``: ``MatrixKernel``
    """

    def __init__(self, n: int, q: int = 0):
        super().__init__()
        if q < 0 or q > n:
            raise ValueError(f"q must satisfy 0 <= q <= n, got q={q}, n={n}")
        self.n = n
        self.p = n - q
        self.q = q
        self.dim = dim = 1 << n
        self.scale = dim**-0.5
        self._use_cl3 = n == 3 and q == 0
        self._use_m4 = (self.p, self.q) in ((3, 1), (2, 2))
        self._use_regular = (not self._use_cl3) and (not self._use_m4) and (n <= 4 or q > 0)

        if self._use_m4:
            self.kernel: nn.Module | None = RealM4Kernel(self.p, self.q)
        elif self._use_regular:
            k = np.arange(dim)
            xor = k[:, None] ^ k[None, :]
            sign = metric_sign(xor, k[None, :], neg_mask_for(self.p, q)).astype(np.float32)
            self.register_buffer("xor", torch.from_numpy(xor.reshape(-1)), persistent=False)
            self.register_buffer("sign", torch.from_numpy(sign), persistent=False)
            self.kernel = None
        elif self._use_cl3:
            self.kernel = None
        else:
            self.kernel = MatrixKernel(n)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        if self._use_cl3:
            return _gp_cl3(a, b) * self.scale
        if self._use_m4:
            assert self.kernel is not None
            return self.kernel.product(a, b) * self.scale
        if self._use_regular:
            dim = self.dim
            left = a.index_select(-1, self.xor).unflatten(-1, (dim, dim)) * self.sign.to(a.dtype)
            return (left @ b.unsqueeze(-1)).squeeze(-1) * self.scale
        assert self.kernel is not None
        return self.kernel.product(a, b) * self.scale


class CliffordSandwich(nn.Module):
    """Normalised head-wise sandwich product ``u_hat v reverse(u_hat)`` in ``Cl(p, q)^H``.

    Uses reversion explicitly (breaking central-pseudoscalar phase symmetry) and normalises ``u``
    by its Euclidean L2 norm so null/light-cone vectors in indefinite signatures never divide by zero.
    """

    def __init__(self, n: int, q: int = 0, eps: float = 1e-6):
        super().__init__()
        self.n = n
        self.p = n - q
        self.q = q
        self.dim = dim = 1 << n
        self.eps = eps
        self.prod = CliffordProduct(n, q=q)
        g = torch.from_numpy(grades(n))
        self.register_buffer("reverse_sign", (-1.0) ** (g * (g - 1) // 2), persistent=False)
        self.scale = float(dim)

    def forward(self, u: Tensor, v: Tensor) -> Tensor:
        u_norm = u.float().norm(dim=-1, keepdim=True).clamp_min(self.eps).to(u.dtype)
        u_hat = u / u_norm
        u_rev = u_hat * self.reverse_sign.to(u.dtype)
        uv = self.prod(u_hat, v)
        return self.prod(uv, u_rev) * self.scale


class ScrambledProduct(nn.Module):
    """Non-associative head-wise bilinear control for ``CliffordProduct`` with identical variance."""

    def __init__(self, n: int, seed: int = 0):
        super().__init__()
        self.n = n
        self.dim = dim = 1 << n
        self.scale = dim**-0.5

        k = np.arange(dim)
        xor = (k[:, None] ^ k[None, :]).reshape(-1)
        rng = np.random.default_rng(seed + 20_011 * n)
        sign = rng.choice([-1.0, 1.0], size=(dim, dim)).astype(np.float32)

        self.register_buffer("xor", torch.from_numpy(xor), persistent=True)
        self.register_buffer("sign", torch.from_numpy(sign), persistent=True)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        dim = self.dim
        left = a.index_select(-1, self.xor).unflatten(-1, (dim, dim)) * self.sign.to(a.dtype)
        return (left @ b.unsqueeze(-1)).squeeze(-1) * self.scale
