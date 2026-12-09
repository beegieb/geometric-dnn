"""Tests proving exact mathematical & gradient equivalence between native M_4(R) and Cl(3,1)/Cl(2,2) blades."""

from __future__ import annotations

import pytest
import torch

from gdnn.layers import CliffordAttention, CliffordProduct
from gdnn.m4_fused import (
    NativeM4Product,
    blades_to_m4,
    m4_geo_gate,
    m4_hybrid_gate,
    m4_mul,
    m4_to_blades,
    orthonormal_m4_basis,
)


@pytest.mark.parametrize("p,q", [(3, 1), (2, 2)])
def test_orthonormal_basis_is_exact_isometry(p: int, q: int):
    to_m4, from_m4 = orthonormal_m4_basis(p, q)
    eye = torch.eye(16)
    torch.testing.assert_close(to_m4 @ to_m4.T, eye, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(to_m4.T @ to_m4, eye, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(from_m4, to_m4.T, atol=1e-6, rtol=1e-6)

    torch.manual_seed(0)
    a = torch.randn(5, 7, 16)
    b = torch.randn(5, 7, 16)
    am = blades_to_m4(a, p, q)
    bm = blades_to_m4(b, p, q)

    # Exact Euclidean norm and inner-product preservation.
    torch.testing.assert_close(am.norm(dim=-1), a.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close((am * bm).sum(dim=-1), (a * b).sum(dim=-1), atol=1e-5, rtol=1e-5)
    # Exact lossless roundtrip back to blades.
    torch.testing.assert_close(m4_to_blades(am, p, q), a, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("p,q", [(3, 1), (2, 2)])
@pytest.mark.parametrize("backend", ["unrolled", "bmm"])
def test_native_m4_product_matches_clifford_product_forward_and_backward(p: int, q: int, backend: str):
    torch.manual_seed(42)
    a_blade = torch.randn(4, 8, 3, 16, requires_grad=True)
    b_blade = torch.randn(4, 8, 3, 16, requires_grad=True)

    cp = CliffordProduct(n=4, q=q)
    ref = cp(a_blade, b_blade)

    a_m4 = blades_to_m4(a_blade.detach(), p, q).requires_grad_(True)
    b_m4 = blades_to_m4(b_blade.detach(), p, q).requires_grad_(True)
    out_m4 = m4_mul(a_m4, b_m4, backend=backend)
    out_blade = m4_to_blades(out_m4, p, q)

    torch.testing.assert_close(out_blade, ref, atol=1e-5, rtol=1e-5)

    # Exact gradient equivalence under the orthogonal basis change.
    grad_blade = torch.randn_like(ref)
    ref.backward(grad_blade)
    out_blade.backward(grad_blade)
    torch.testing.assert_close(m4_to_blades(a_m4.grad, p, q), a_blade.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m4_to_blades(b_m4.grad, p, q), b_blade.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("p,q", [(3, 1), (2, 2)])
def test_native_m4_geo_gate_matches_clifford_attention_exact(p: int, q: int):
    """Full end-to-end equivalence of Cl(3,1) CliffordAttention(mode='geo-gate') in M4 coordinates."""
    torch.manual_seed(123)
    b, t, d_model, heads = 2, 12, 64, 2
    attn = CliffordAttention(d_model, heads, n=4, q=q, mode="geo-gate")
    with torch.no_grad():
        attn.res_gate.copy_(torch.randn_like(attn.res_gate))

    x = torch.randn(b, t, d_model)
    out_ref, inter = attn.forward_with_intermediates(x)

    # Map Q, C into native orthonormal M4 coordinates, apply m4_geo_gate, map back to blades.
    q_m4 = blades_to_m4(inter["q"], p, q)
    c_m4 = blades_to_m4(inter["context"], p, q)
    y_m4 = m4_geo_gate(q_m4, c_m4, attn.res_gate, eps=attn.eps, backend="unrolled")
    y_blade = m4_to_blades(y_m4, p, q)

    torch.testing.assert_close(y_blade, inter["composed"], atol=1e-5, rtol=1e-5)
    out_m4_path = attn.proj(y_blade.reshape(b, t, d_model))
    torch.testing.assert_close(out_m4_path, out_ref, atol=1e-5, rtol=1e-5)


def test_m4_geo_gate_supports_token_conditioned_gates_and_unit_variance():
    torch.manual_seed(7)
    b, t, m = 4, 16, 8
    q = torch.randn(b, t, m, 16)
    c = torch.randn(b, t, m, 16)
    # Token-conditioned gate logits of shape (B, T, M)
    g_tok = torch.zeros(b, t, m)
    y_tok = m4_geo_gate(q, c, g_tok, backend="unrolled")
    y_static = m4_geo_gate(q, c, torch.zeros(m), backend="unrolled")
    torch.testing.assert_close(y_tok, y_static, atol=1e-6, rtol=1e-6)
    # Unit variance check at initialization (both c and prod have unit variance, convex blend preserves it)
    assert abs(y_tok.std().item() - 1.0) < 0.05


def test_native_m4_product_module_associativity_and_roundtrip():
    torch.manual_seed(9)
    mod = NativeM4Product(3, 1, backend="unrolled")
    a, b, c = torch.randn(3, 5, 16), torch.randn(3, 5, 16), torch.randn(3, 5, 16)
    torch.testing.assert_close(mod(mod(a, b), c), mod(a, mod(b, c)), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mod.from_blades(mod.to_blades(a)), a, atol=1e-5, rtol=1e-5)


def test_m4_hybrid_gate_simplex_limits_and_unit_variance():
    torch.manual_seed(11)
    b, t, m = 4, 16, 8
    q = torch.randn(b, t, m, 16)
    c = torch.randn(b, t, m, 16)
    # Zero-init -> (1/3, 1/3, 1/3) variance-preserving blend (unit variance!)
    y_static = m4_hybrid_gate(q, c, torch.zeros(m, 3))
    y_tok = m4_hybrid_gate(q, c, torch.zeros(b, t, m, 3))
    torch.testing.assert_close(y_static, y_tok, atol=1e-6, rtol=1e-6)
    assert abs(y_static.std().item() - 1.0) < 0.06

    # Extreme simplex corners match exact Copy, exact 1D Diag, and exact Cl(3,1) product!
    copy_logits = torch.tensor([[30.0, -30.0, -30.0]]).expand(m, 3)
    diag_logits = torch.tensor([[-30.0, 30.0, -30.0]]).expand(m, 3)
    sta_logits = torch.tensor([[-30.0, -30.0, 30.0]]).expand(m, 3)

    q_hat = q / (q.pow(2).mean(dim=-1, keepdim=True) + 1e-6).sqrt()
    torch.testing.assert_close(m4_hybrid_gate(q, c, copy_logits), c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m4_hybrid_gate(q, c, diag_logits), q_hat * c, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m4_hybrid_gate(q, c, sta_logits), m4_mul(q_hat, c), atol=1e-5, rtol=1e-5)
