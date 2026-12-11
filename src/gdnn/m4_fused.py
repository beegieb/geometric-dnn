"""Fast native M_4(R) kernels for Cl(3, 1) and Cl(2, 2) spacetime algebra.

Because ``Cl(3, 1) ≅ M_4(R)`` (and ``Cl(2, 2) ≅ M_4(R)``) via an exact orthogonal
change of basis ``Psi: R^16 -> R^{4x4}`` satisfying

    <Psi(a), Psi(b)>_F = <a, b>_{R^16}
    Psi((a * b) / sqrt(16)) = 0.5 * (Psi(a) @ Psi(b)),

every Euclidean-norm-preserving Transformer operation (RMSNorm, SDPA dot products,
convex residual gating, AdamW weight decay, and initialization) is mathematically
identical in native ``M_4(R)`` coordinates without running per-layer ``to_w`` /
``from_w`` basis projections.

During training, hidden multivectors live directly in flattened orthonormal
``M_4(R)`` layout ``(..., 16)`` (row-major ``4 x 4``), so a geometric product is
a single fused 4x4 real matmul (zero basis-conversion overhead). Whenever
interpretability probes are run, :func:`m4_to_blades` maps tensors losslessly back
into standard bitmask ``Cl(3, 1)`` / ``Cl(2, 2)`` blade order.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .kernels import RealM4Kernel

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/MPS environments without triton
    triton = None
    tl = None
    HAS_TRITON = False


def orthonormal_m4_basis(p: int = 3, q: int = 1) -> tuple[Tensor, Tensor]:
    """Return exact orthogonal 16x16 matrices ``(to_m4, from_m4)`` for ``Cl(p, q)``.

    ``to_m4`` maps bitmask blades ``(..., 16)`` to orthonormal flattened ``M_4(R)``
    coordinates such that:
      - ``to_m4 @ to_m4.T == I_16`` and ``from_m4 == to_m4.T``
      - ``(a @ to_m4)`` has identical L2 norm and inner products to ``a``
      - ``m4_mul(a @ to_m4, b @ to_m4) @ from_m4 == CliffordProduct(a, b)``
    """
    kern = RealM4Kernel(p, q)
    # RealM4Kernel has Tr(M_A^T M_B) = 4 delta_{AB}, so scaling by 0.5 makes it strictly orthogonal.
    to_m4 = (kern.to_w * 0.5).contiguous()
    from_m4 = (kern.from_w * 2.0).contiguous()
    return to_m4, from_m4


def blades_to_m4(x: Tensor, p: int = 3, q: int = 1) -> Tensor:
    """Losslessly map bitmask ``Cl(p, q)`` multivectors ``(..., 16)`` to orthonormal ``M_4(R)``."""
    to_m4, _ = orthonormal_m4_basis(p, q)
    return x @ to_m4.to(device=x.device, dtype=x.dtype)


def m4_to_blades(x: Tensor, p: int = 3, q: int = 1) -> Tensor:
    """Losslessly map orthonormal ``M_4(R)`` coordinates ``(..., 16)`` back to bitmask ``Cl(p, q)`` blades."""
    _, from_m4 = orthonormal_m4_basis(p, q)
    return x @ from_m4.to(device=x.device, dtype=x.dtype)


def m4_mul_unrolled(a: Tensor, b: Tensor) -> Tensor:
    """Fused-friendly unrolled ``0.5 * (A @ B)`` on flattened ``(..., 16)`` ``M_4(R)`` tensors.

    Uses pure elementwise ops so ``torch.compile`` (TorchInductor) lowers the entire
    4x4 product — together with any adjacent RMS norm and residual gate — into a
    single Triton register kernel with zero cuBLAS launch overhead.
    """
    (
        a00, a01, a02, a03,
        a10, a11, a12, a13,
        a20, a21, a22, a23,
        a30, a31, a32, a33,
    ) = a.unbind(-1)
    (
        b00, b01, b02, b03,
        b10, b11, b12, b13,
        b20, b21, b22, b23,
        b30, b31, b32, b33,
    ) = b.unbind(-1)

    c00 = a00 * b00 + a01 * b10 + a02 * b20 + a03 * b30
    c01 = a00 * b01 + a01 * b11 + a02 * b21 + a03 * b31
    c02 = a00 * b02 + a01 * b12 + a02 * b22 + a03 * b32
    c03 = a00 * b03 + a01 * b13 + a02 * b23 + a03 * b33

    c10 = a10 * b00 + a11 * b10 + a12 * b20 + a13 * b30
    c11 = a10 * b01 + a11 * b11 + a12 * b21 + a13 * b31
    c12 = a10 * b02 + a11 * b12 + a12 * b22 + a13 * b32
    c13 = a10 * b03 + a11 * b13 + a12 * b23 + a13 * b33

    c20 = a20 * b00 + a21 * b10 + a22 * b20 + a23 * b30
    c21 = a20 * b01 + a21 * b11 + a22 * b21 + a23 * b31
    c22 = a20 * b02 + a21 * b12 + a22 * b22 + a23 * b32
    c23 = a20 * b03 + a21 * b13 + a22 * b23 + a23 * b33

    c30 = a30 * b00 + a31 * b10 + a32 * b20 + a33 * b30
    c31 = a30 * b01 + a31 * b11 + a32 * b21 + a33 * b31
    c32 = a30 * b02 + a31 * b12 + a32 * b22 + a33 * b32
    c33 = a30 * b03 + a31 * b13 + a32 * b23 + a33 * b33

    return 0.5 * torch.stack(
        (
            c00, c01, c02, c03,
            c10, c11, c12, c13,
            c20, c21, c22, c23,
            c30, c31, c32, c33,
        ),
        dim=-1,
    )


def m4_mul_bmm(a: Tensor, b: Tensor) -> Tensor:
    """Batched 4x4 matmul ``0.5 * (A @ B)`` on flattened ``(..., 16)`` ``M_4(R)`` tensors."""
    return 0.5 * (a.unflatten(-1, (4, 4)) @ b.unflatten(-1, (4, 4))).flatten(-2)


if HAS_TRITON:  # pragma: no cover - verified on Colab CUDA

    @triton.jit
    def _m4_mul_fwd_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        n_mvs,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_mvs
        base = offs * 16

        a00 = tl.load(a_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        a01 = tl.load(a_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        a02 = tl.load(a_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        a03 = tl.load(a_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        a10 = tl.load(a_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        a11 = tl.load(a_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        a12 = tl.load(a_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        a13 = tl.load(a_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        a20 = tl.load(a_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        a21 = tl.load(a_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        a22 = tl.load(a_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        a23 = tl.load(a_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        a30 = tl.load(a_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        a31 = tl.load(a_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        a32 = tl.load(a_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        a33 = tl.load(a_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        b00 = tl.load(b_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        b01 = tl.load(b_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        b02 = tl.load(b_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        b03 = tl.load(b_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        b10 = tl.load(b_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        b11 = tl.load(b_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        b12 = tl.load(b_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        b13 = tl.load(b_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        b20 = tl.load(b_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        b21 = tl.load(b_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        b22 = tl.load(b_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        b23 = tl.load(b_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        b30 = tl.load(b_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        b31 = tl.load(b_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        b32 = tl.load(b_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        b33 = tl.load(b_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        tl.store(out_ptr + base + 0, 0.5 * (a00 * b00 + a01 * b10 + a02 * b20 + a03 * b30), mask=mask)
        tl.store(out_ptr + base + 1, 0.5 * (a00 * b01 + a01 * b11 + a02 * b21 + a03 * b31), mask=mask)
        tl.store(out_ptr + base + 2, 0.5 * (a00 * b02 + a01 * b12 + a02 * b22 + a03 * b32), mask=mask)
        tl.store(out_ptr + base + 3, 0.5 * (a00 * b03 + a01 * b13 + a02 * b23 + a03 * b33), mask=mask)

        tl.store(out_ptr + base + 4, 0.5 * (a10 * b00 + a11 * b10 + a12 * b20 + a13 * b30), mask=mask)
        tl.store(out_ptr + base + 5, 0.5 * (a10 * b01 + a11 * b11 + a12 * b21 + a13 * b31), mask=mask)
        tl.store(out_ptr + base + 6, 0.5 * (a10 * b02 + a11 * b12 + a12 * b22 + a13 * b32), mask=mask)
        tl.store(out_ptr + base + 7, 0.5 * (a10 * b03 + a11 * b13 + a12 * b23 + a13 * b33), mask=mask)

        tl.store(out_ptr + base + 8, 0.5 * (a20 * b00 + a21 * b10 + a22 * b20 + a23 * b30), mask=mask)
        tl.store(out_ptr + base + 9, 0.5 * (a20 * b01 + a21 * b11 + a22 * b21 + a23 * b31), mask=mask)
        tl.store(out_ptr + base + 10, 0.5 * (a20 * b02 + a21 * b12 + a22 * b22 + a23 * b32), mask=mask)
        tl.store(out_ptr + base + 11, 0.5 * (a20 * b03 + a21 * b13 + a22 * b23 + a23 * b33), mask=mask)

        tl.store(out_ptr + base + 12, 0.5 * (a30 * b00 + a31 * b10 + a32 * b20 + a33 * b30), mask=mask)
        tl.store(out_ptr + base + 13, 0.5 * (a30 * b01 + a31 * b11 + a32 * b21 + a33 * b31), mask=mask)
        tl.store(out_ptr + base + 14, 0.5 * (a30 * b02 + a31 * b12 + a32 * b22 + a33 * b32), mask=mask)
        tl.store(out_ptr + base + 15, 0.5 * (a30 * b03 + a31 * b13 + a32 * b23 + a33 * b33), mask=mask)

    @triton.jit
    def _m4_mul_bwd_kernel(
        a_ptr,
        b_ptr,
        do_ptr,
        da_ptr,
        db_ptr,
        n_mvs,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_mvs
        base = offs * 16

        a00 = tl.load(a_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        a01 = tl.load(a_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        a02 = tl.load(a_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        a03 = tl.load(a_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        a10 = tl.load(a_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        a11 = tl.load(a_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        a12 = tl.load(a_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        a13 = tl.load(a_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        a20 = tl.load(a_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        a21 = tl.load(a_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        a22 = tl.load(a_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        a23 = tl.load(a_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        a30 = tl.load(a_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        a31 = tl.load(a_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        a32 = tl.load(a_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        a33 = tl.load(a_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        b00 = tl.load(b_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        b01 = tl.load(b_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        b02 = tl.load(b_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        b03 = tl.load(b_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        b10 = tl.load(b_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        b11 = tl.load(b_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        b12 = tl.load(b_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        b13 = tl.load(b_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        b20 = tl.load(b_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        b21 = tl.load(b_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        b22 = tl.load(b_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        b23 = tl.load(b_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        b30 = tl.load(b_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        b31 = tl.load(b_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        b32 = tl.load(b_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        b33 = tl.load(b_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        g00 = tl.load(do_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        g01 = tl.load(do_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        g02 = tl.load(do_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        g03 = tl.load(do_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        g10 = tl.load(do_ptr + base + 4, mask=mask, other=0.0).to(tl.float32)
        g11 = tl.load(do_ptr + base + 5, mask=mask, other=0.0).to(tl.float32)
        g12 = tl.load(do_ptr + base + 6, mask=mask, other=0.0).to(tl.float32)
        g13 = tl.load(do_ptr + base + 7, mask=mask, other=0.0).to(tl.float32)
        g20 = tl.load(do_ptr + base + 8, mask=mask, other=0.0).to(tl.float32)
        g21 = tl.load(do_ptr + base + 9, mask=mask, other=0.0).to(tl.float32)
        g22 = tl.load(do_ptr + base + 10, mask=mask, other=0.0).to(tl.float32)
        g23 = tl.load(do_ptr + base + 11, mask=mask, other=0.0).to(tl.float32)
        g30 = tl.load(do_ptr + base + 12, mask=mask, other=0.0).to(tl.float32)
        g31 = tl.load(do_ptr + base + 13, mask=mask, other=0.0).to(tl.float32)
        g32 = tl.load(do_ptr + base + 14, mask=mask, other=0.0).to(tl.float32)
        g33 = tl.load(do_ptr + base + 15, mask=mask, other=0.0).to(tl.float32)

        # dA = 0.5 * (dOut @ B^T)
        tl.store(da_ptr + base + 0, 0.5 * (g00 * b00 + g01 * b01 + g02 * b02 + g03 * b03), mask=mask)
        tl.store(da_ptr + base + 1, 0.5 * (g00 * b10 + g01 * b11 + g02 * b12 + g03 * b13), mask=mask)
        tl.store(da_ptr + base + 2, 0.5 * (g00 * b20 + g01 * b21 + g02 * b22 + g03 * b23), mask=mask)
        tl.store(da_ptr + base + 3, 0.5 * (g00 * b30 + g01 * b31 + g02 * b32 + g03 * b33), mask=mask)

        tl.store(da_ptr + base + 4, 0.5 * (g10 * b00 + g11 * b01 + g12 * b02 + g13 * b03), mask=mask)
        tl.store(da_ptr + base + 5, 0.5 * (g10 * b10 + g11 * b11 + g12 * b12 + g13 * b13), mask=mask)
        tl.store(da_ptr + base + 6, 0.5 * (g10 * b20 + g11 * b21 + g12 * b22 + g13 * b23), mask=mask)
        tl.store(da_ptr + base + 7, 0.5 * (g10 * b30 + g11 * b31 + g12 * b32 + g13 * b33), mask=mask)

        tl.store(da_ptr + base + 8, 0.5 * (g20 * b00 + g21 * b01 + g22 * b02 + g23 * b03), mask=mask)
        tl.store(da_ptr + base + 9, 0.5 * (g20 * b10 + g21 * b11 + g22 * b12 + g23 * b13), mask=mask)
        tl.store(da_ptr + base + 10, 0.5 * (g20 * b20 + g21 * b21 + g22 * b22 + g23 * b23), mask=mask)
        tl.store(da_ptr + base + 11, 0.5 * (g20 * b30 + g21 * b31 + g22 * b32 + g23 * b33), mask=mask)

        tl.store(da_ptr + base + 12, 0.5 * (g30 * b00 + g31 * b01 + g32 * b02 + g33 * b03), mask=mask)
        tl.store(da_ptr + base + 13, 0.5 * (g30 * b10 + g31 * b11 + g32 * b12 + g33 * b13), mask=mask)
        tl.store(da_ptr + base + 14, 0.5 * (g30 * b20 + g31 * b21 + g32 * b22 + g33 * b23), mask=mask)
        tl.store(da_ptr + base + 15, 0.5 * (g30 * b30 + g31 * b31 + g32 * b32 + g33 * b33), mask=mask)

        # dB = 0.5 * (A^T @ dOut)
        tl.store(db_ptr + base + 0, 0.5 * (a00 * g00 + a10 * g10 + a20 * g20 + a30 * g30), mask=mask)
        tl.store(db_ptr + base + 1, 0.5 * (a00 * g01 + a10 * g11 + a20 * g21 + a30 * g31), mask=mask)
        tl.store(db_ptr + base + 2, 0.5 * (a00 * g02 + a10 * g12 + a20 * g22 + a30 * g32), mask=mask)
        tl.store(db_ptr + base + 3, 0.5 * (a00 * g03 + a10 * g13 + a20 * g23 + a30 * g33), mask=mask)

        tl.store(db_ptr + base + 4, 0.5 * (a01 * g00 + a11 * g10 + a21 * g20 + a31 * g30), mask=mask)
        tl.store(db_ptr + base + 5, 0.5 * (a01 * g01 + a11 * g11 + a21 * g21 + a31 * g31), mask=mask)
        tl.store(db_ptr + base + 6, 0.5 * (a01 * g02 + a11 * g12 + a21 * g22 + a31 * g32), mask=mask)
        tl.store(db_ptr + base + 7, 0.5 * (a01 * g03 + a11 * g13 + a21 * g23 + a31 * g33), mask=mask)

        tl.store(db_ptr + base + 8, 0.5 * (a02 * g00 + a12 * g10 + a22 * g20 + a32 * g30), mask=mask)
        tl.store(db_ptr + base + 9, 0.5 * (a02 * g01 + a12 * g11 + a22 * g21 + a32 * g31), mask=mask)
        tl.store(db_ptr + base + 10, 0.5 * (a02 * g02 + a12 * g12 + a22 * g22 + a32 * g32), mask=mask)
        tl.store(db_ptr + base + 11, 0.5 * (a02 * g03 + a12 * g13 + a22 * g23 + a32 * g33), mask=mask)

        tl.store(db_ptr + base + 12, 0.5 * (a03 * g00 + a13 * g10 + a23 * g20 + a33 * g30), mask=mask)
        tl.store(db_ptr + base + 13, 0.5 * (a03 * g01 + a13 * g11 + a23 * g21 + a33 * g31), mask=mask)
        tl.store(db_ptr + base + 14, 0.5 * (a03 * g02 + a13 * g12 + a23 * g22 + a33 * g32), mask=mask)
        tl.store(db_ptr + base + 15, 0.5 * (a03 * g03 + a13 * g13 + a23 * g23 + a33 * g33), mask=mask)

    class _TritonM4MulFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
            a_c = a.contiguous()
            b_c = b.contiguous()
            out = torch.empty_like(a_c)
            n_mvs = a_c.numel() // 16
            block = 128
            grid = ((n_mvs + block - 1) // block,)
            _m4_mul_fwd_kernel[grid](a_c, b_c, out, n_mvs, BLOCK=block)
            ctx.save_for_backward(a_c, b_c)
            return out

        @staticmethod
        def backward(ctx, grad_out: Tensor) -> tuple[Tensor, Tensor]:
            a_c, b_c = ctx.saved_tensors
            do_c = grad_out.contiguous()
            da = torch.empty_like(a_c)
            db = torch.empty_like(b_c)
            n_mvs = a_c.numel() // 16
            block = 128
            grid = ((n_mvs + block - 1) // block,)
            _m4_mul_bwd_kernel[grid](a_c, b_c, do_c, da, db, n_mvs, BLOCK=block)
            return da, db


def m4_mul_triton(a: Tensor, b: Tensor) -> Tensor:
    """Explicit Triton fused 4x4 matmul on CUDA (falls back to ``m4_mul_unrolled`` otherwise)."""
    if HAS_TRITON and a.is_cuda and b.is_cuda and a.shape == b.shape:
        return _TritonM4MulFn.apply(a, b)
    return m4_mul_unrolled(a, b)


def m4_mul(a: Tensor, b: Tensor, backend: str = "unrolled") -> Tensor:
    """Native orthonormal ``M_4(R)`` product ``0.5 * (A @ B)`` on ``(..., 16)`` tensors.

    ``backend``:
      - ``"unrolled"`` (default): pure elementwise ops; ``torch.compile`` fuses this +
        neighboring RMSNorm / gate blend into a single Triton kernel with no graph breaks.
      - ``"bmm"``: batched ``(4, 4) @ (4, 4)`` via ``torch.matmul``.
      - ``"triton"``: explicit custom Triton kernel on CUDA (for eager-mode CUDA runs).
    """
    if backend == "unrolled":
        return m4_mul_unrolled(a, b)
    if backend == "bmm":
        return m4_mul_bmm(a, b)
    if backend == "triton":
        return m4_mul_triton(a, b)
    raise ValueError(f"unknown M4 backend {backend!r}; choose 'unrolled', 'bmm', or 'triton'")


def m4_geo_gate(
    q_mv: Tensor,
    c_mv: Tensor,
    gate_logits: Tensor,
    eps: float = 1e-6,
    backend: str = "unrolled",
) -> Tensor:
    """Variance-preserving balanced-gated Clifford composition in native ``M_4(R)`` space.

    Computes::

        q_hat = q_mv / sqrt(mean(q_mv^2, dim=-1, keepdim=True) + eps)
        prod  = 0.5 * (q_hat @ c_mv)
        g     = sigmoid(gate_logits)
        out   = ((1 - g) * c_mv + g * prod) / sqrt((1 - g)^2 + g^2)

    Supports both static per-multivector gates ``gate_logits`` of shape ``(M,)`` and
    token-conditioned gates of shape ``(B, T, M)`` or ``(B, T, M, 1)``.
    """
    q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + eps).sqrt().to(q_mv.dtype)
    q_hat = q_mv / q_rms
    prod = m4_mul(q_hat, c_mv, backend=backend)

    g = torch.sigmoid(gate_logits.float())
    if g.ndim == 1:
        g = g[None, None, :, None]
    elif g.ndim == 3:
        g = g.unsqueeze(-1)
    denom = ((1.0 - g).pow(2) + g.pow(2)).sqrt()
    w_c = ((1.0 - g) / denom).to(c_mv.dtype)
    w_p = (g / denom).to(c_mv.dtype)
    return w_c * c_mv + w_p * prod


def m4_hybrid_gate(
    q_mv: Tensor,
    c_mv: Tensor,
    gate_logits: Tensor,
    eps: float = 1e-6,
    backend: str = "unrolled",
) -> Tensor:
    """Variance-preserving 3-way simplex blend of Copy, 1D Hadamard Diag, and Cl(3, 1) Product.

    Computes::

        q_hat = q_mv / sqrt(mean(q_mv^2, dim=-1, keepdim=True) + eps)
        diag  = q_hat * c_mv
        sta   = 0.5 * (q_hat @ c_mv)        # exact Cl(3, 1) geometric product in M_4(R)
        w     = softmax(gate_logits, dim=-1) # (..., 3) -> (w_copy, w_diag, w_sta), init (1/3, 1/3, 1/3)
        out   = (w_copy * c_mv + w_diag * diag + w_sta * sta) / sqrt(w_copy^2 + w_diag^2 + w_sta^2)

    Supports both static per-multivector logits ``(M, 3)`` and token-conditioned logits ``(B, T, M, 3)``.
    """
    q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + eps).sqrt().to(q_mv.dtype)
    q_hat = q_mv / q_rms
    diag = q_hat * c_mv
    sta = m4_mul(q_hat, c_mv, backend=backend)

    w = torch.softmax(gate_logits.float(), dim=-1)  # (M, 3) or (B, T, M, 3)
    if w.ndim == 2:
        w = w[None, None, :, :]  # (1, 1, M, 3)
    denom = w.pow(2).sum(dim=-1, keepdim=True).sqrt()
    wn = (w / denom).to(c_mv.dtype)
    w_c, w_d, w_s = wn[..., 0:1], wn[..., 1:2], wn[..., 2:3]
    return w_c * c_mv + w_d * diag + w_s * sta


def m4_headsplit_gate(
    q_mv: Tensor,
    c_mv: Tensor,
    gate_logits: Tensor,
    split_m: int,
    eps: float = 1e-6,
    backend: str = "unrolled",
) -> Tensor:
    """Disjoint head-split Copy-vs-Compose blend: first ``split_m`` multivectors use 1D Hadamard
    gating (``diag``) and the remaining ``M - split_m`` use exact ``Cl(3, 1)`` geometric product
    in native ``M_4(R)`` space (``sta``).

    Eliminates shared-``Q`` geometric interference between isotropic 1D coordinate gating
    (``G0 ~ 0.06``) and near-identity Clifford composition (``G0 ~ 0.58``) while preserving
    exact parameter parity with standalone ``diag-tok`` and ``sta-tok`` arms.
    """
    q_rms = (q_mv.float().pow(2).mean(dim=-1, keepdim=True) + eps).sqrt().to(q_mv.dtype)
    q_hat = q_mv / q_rms

    prod_d = q_hat[..., :split_m, :] * c_mv[..., :split_m, :]
    prod_s = m4_mul(q_hat[..., split_m:, :], c_mv[..., split_m:, :], backend=backend)
    prod = torch.cat((prod_d, prod_s), dim=-2)

    g = torch.sigmoid(gate_logits.float())
    if g.ndim == 1:
        g = g[None, None, :, None]
    elif g.ndim == 3:
        g = g.unsqueeze(-1)
    denom = ((1.0 - g).pow(2) + g.pow(2)).sqrt()
    w_c = ((1.0 - g) / denom).to(c_mv.dtype)
    w_p = (g / denom).to(c_mv.dtype)
    return w_c * c_mv + w_p * prod


class NativeM4Product(nn.Module):
    """Zero-basis-overhead ``Cl(3, 1)`` / ``Cl(2, 2)`` product operating in orthonormal ``M_4(R)``."""

    def __init__(self, p: int = 3, q: int = 1, backend: str = "unrolled"):
        super().__init__()
        if (p, q) not in ((3, 1), (2, 2)):
            raise ValueError(f"NativeM4Product supports (3, 1) and (2, 2), got ({p}, {q})")
        self.p = p
        self.q = q
        self.n = 4
        self.dim = 16
        self.backend = backend
        to_m4, from_m4 = orthonormal_m4_basis(p, q)
        self.register_buffer("to_m4", to_m4, persistent=False)
        self.register_buffer("from_m4", from_m4, persistent=False)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return m4_mul(a, b, backend=self.backend)

    def to_blades(self, x: Tensor) -> Tensor:
        """Losslessly map native ``M_4(R)`` tensor ``(..., 16)`` back to ``Cl(p, q)`` bitmask blades."""
        return x @ self.from_m4.to(device=x.device, dtype=x.dtype)

    def from_blades(self, x: Tensor) -> Tensor:
        """Losslessly map ``Cl(p, q)`` bitmask blades ``(..., 16)`` into native ``M_4(R)`` coordinates."""
        return x @ self.to_m4.to(device=x.device, dtype=x.dtype)
