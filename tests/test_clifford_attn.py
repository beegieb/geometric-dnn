"""Unit tests for CliffordAttention and CliffordRotorPosEnc across Euclidean and spacetime signatures."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from gdnn.blades import blade_norm_signs
from gdnn.layers import CLIFFORD_ATTN_MODES, CliffordAttention, CliffordRotorPosEnc


@pytest.mark.parametrize(
    "n,q",
    [(2, 0), (3, 0), (4, 0), (4, 1), (4, 3), (4, 2)],
)
def test_rotor_pos_unit_norm_and_invertible(n: int, q: int):
    torch.manual_seed(0)
    dim = 1 << n
    m = 4
    rope = CliffordRotorPosEnc(m, n=n, q=q)
    x = torch.randn(2, 7, m, dim)

    rx = rope.apply(x, inverse=False)
    back = rope.apply(rx, inverse=True)

    torch.testing.assert_close(rx.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(back, x, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "n,q,metric_score",
    [(3, 0, False), (4, 1, False), (4, 1, True), (4, 3, True)],
)
def test_rotor_pos_exact_relative_invariance(n: int, q: int, metric_score: bool):
    """Shifting positions (t, s) -> (t+d, s+d) leaves QK scores & transported values invariant."""
    torch.manual_seed(42)
    dim = 1 << n
    m = 3
    rope = CliffordRotorPosEnc(m, n=n, q=q)

    # Constant query/key/value multivectors evaluated at shifted positions
    q_vec = torch.randn(1, 1, m, dim)
    k_vec = torch.randn(1, 1, m, dim)
    v_vec = torch.randn(1, 1, m, dim)

    t_max = 10
    q_all = rope.apply(q_vec.expand(1, t_max, m, dim), inverse=False)  # (1, T, M, D)
    k_all = rope.apply(k_vec.expand(1, t_max, m, dim), inverse=False)
    v_all = rope.apply(v_vec.expand(1, t_max, m, dim), inverse=False)

    eta = torch.from_numpy(blade_norm_signs(n - q, q)).float() if metric_score else torch.ones(dim)

    # Score(t=2, s=0) must equal Score(t=7, s=5)
    score_2_0 = (q_all[0, 2] * (k_all[0, 0] * eta)).sum(dim=-1)
    score_7_5 = (q_all[0, 7] * (k_all[0, 5] * eta)).sum(dim=-1)
    torch.testing.assert_close(score_2_0, score_7_5, atol=1e-5, rtol=1e-5)

    # Parallel transported value: R(-t) * (R(s) * v) must depend ONLY on (s - t)
    r_inv_2 = rope.rotors(t_max, q_vec.device, q_vec.dtype, inverse=True)[:, 2:3]
    r_inv_7 = rope.rotors(t_max, q_vec.device, q_vec.dtype, inverse=True)[:, 7:8]
    tv_2_0 = rope.prod(r_inv_2, v_all[:, 0:1]) * rope._unscale
    tv_7_5 = rope.prod(r_inv_7, v_all[:, 5:6]) * rope._unscale
    torch.testing.assert_close(tv_2_0, tv_7_5, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "mode,n,q",
    [
        ("geo", 3, 0),
        ("geo", 4, 1),
        ("geo", 4, 3),
        ("geo", 4, 2),
        ("sandwich", 3, 0),
        ("sandwich", 4, 1),
        ("sandwich", 4, 3),
    ],
)
def test_clifford_attn_matches_explicit_pairwise_composition(mode: str, n: int, q: int):
    """O(T) FlashAttention + 1 product must exactly equal explicit O(T^2) sum_s alpha_{t,s} prod(Q_t, V_s)."""
    torch.manual_seed(7)
    d_model, attn_heads = 32, 2
    attn = CliffordAttention(d_model, attn_heads, n=n, q=q, mode=mode)
    x = torch.randn(2, 6, d_model)

    out, inter = attn.forward_with_intermediates(x)

    # Brute-force O(T^2) reference: compute alpha_{t,s} explicitly, apply prod(Q_t, V_s) for every (t,s), sum
    b, t, _ = x.shape
    q_mv, k_mv, v_mv = inter["q"], inter["k"], inter["v"]  # (B, T, M, D)
    qh = q_mv.reshape(b, t, attn_heads, attn.head_dim).transpose(1, 2)
    kh = k_mv.reshape(b, t, attn_heads, attn.head_dim).transpose(1, 2)
    logits = (qh @ kh.transpose(-2, -1)) / math.sqrt(attn.head_dim)
    mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(mask, float("-inf"))
    alpha = F.softmax(logits, dim=-1)  # (B, nh, T, T)

    # Expand alpha to per-multivector (B, M, T, T)
    alpha_mv = alpha.repeat_interleave(attn.mvs_per_head, dim=1)  # (B, M, T, T)

    if mode == "geo":
        q_rms = (q_mv.pow(2).mean(dim=-1, keepdim=True) + attn.eps).sqrt()
        q_op = q_mv / q_rms
    else:
        q_op = q_mv

    # Pairwise prod(q_op[:, t], v_mv[:, s]) for all (t, s)
    q_pair = q_op.unsqueeze(2).expand(b, t, t, attn.num_mvs, attn.dim)  # (B, T_q, T_k, M, D)
    v_pair = v_mv.unsqueeze(1).expand(b, t, t, attn.num_mvs, attn.dim)
    assert attn.prod is not None
    pair_prod = attn.prod(q_pair, v_pair)  # (B, T_q, T_k, M, D)
    ref_y = torch.einsum("bmts,btsmd->btmd", alpha_mv, pair_prod)
    ref_out = attn.proj(ref_y.reshape(b, t, d_model))

    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)


def test_clifford_attn_iso_params_causality_and_gradients():
    d_model, attn_heads, n, q = 32, 2, 3, 0
    param_counts = {}
    for mode in CLIFFORD_ATTN_MODES:
        torch.manual_seed(0)
        mod = CliffordAttention(d_model, attn_heads, n=n, q=q, mode=mode)
        param_counts[mode] = sum(p.numel() for p in mod.parameters())

        # Strict causality: perturbing token t >= 3 must not alter outputs at t < 3
        x1 = torch.randn(2, 6, d_model, requires_grad=True)
        x2 = x1.detach().clone()
        x2[:, 3:, :] += 5.0
        y1 = mod(x1)
        y2 = mod(x2)
        torch.testing.assert_close(y1[:, :3], y2[:, :3], atol=1e-5, rtol=1e-5)

        # Gradients finite
        y1.pow(2).mean().backward()
        assert x1.grad is not None and torch.isfinite(x1.grad).all()
        for p in mod.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    # Exact zero-extra-parameter equivalence across the 6 non-gated modes, and exact +num_mvs across the 4 gated modes
    ungated = ("std", "diag-gate", "geo", "geo-res", "sandwich", "scrambled")
    gated = ("diag-res-gate", "geo-gate", "sandwich-gate", "scrambled-gate")
    assert len({param_counts[m] for m in ungated}) == 1, f"Ungated param counts differed: {param_counts}"
    assert len({param_counts[m] for m in gated}) == 1, f"Gated param counts differed: {param_counts}"
    assert param_counts["geo-gate"] == param_counts["std"] + (d_model // (1 << n))

    # Balanced sigmoid gate starts identical to geo-res (g=0.5) and gets non-zero step-1 gradient on res_gate
    torch.manual_seed(123)
    m_res = CliffordAttention(d_model, attn_heads, n=n, q=q, mode="geo-res")
    torch.manual_seed(123)
    m_gate = CliffordAttention(d_model, attn_heads, n=n, q=q, mode="geo-gate")
    x = torch.randn(2, 5, d_model)
    y_res = m_res(x)
    y_gate = m_gate(x)
    torch.testing.assert_close(y_gate, y_res, atol=1e-6, rtol=1e-6)
    y_gate.pow(2).mean().backward()
    assert m_gate.res_gate is not None and m_gate.res_gate.grad is not None
    assert m_gate.res_gate.grad.abs().sum().item() > 0.0

    # Rotor-RoPE + Minkowski Geo attention: causality + finite grads including bivector frequencies
    mod_rope = CliffordAttention(32, 2, n=4, q=1, mode="geo", use_rotor_pos=True, metric_score=True)
    x1 = torch.randn(2, 6, 32, requires_grad=True)
    x2 = x1.detach().clone()
    x2[:, 4:, :] -= 4.0
    y1 = mod_rope(x1)
    y2 = mod_rope(x2)
    torch.testing.assert_close(y1[:, :4], y2[:, :4], atol=1e-5, rtol=1e-5)
    y1.pow(2).mean().backward()
    assert mod_rope.rotor_pos is not None
    assert mod_rope.rotor_pos.bivector.grad is not None
    assert torch.isfinite(mod_rope.rotor_pos.bivector.grad).all()


def test_sequence_transformer_clifford_attn_and_probes():
    from gdnn.experiments.seq_clifford import SequenceTransformer
    from gdnn.probes import format_internal_probe_markdown, probe_transformer_internals

    torch.manual_seed(0)
    model = SequenceTransformer(
        arm="dense-geoglu",
        vocab_size=10,
        num_classes=48,
        max_len=8,
        d_model=32,
        layers=2,
        attn_heads=2,
        n=4,
        q=1,
        attn_mode="geo",
        attn_use_rotor_pos=True,
        attn_metric_score=True,
        drop_abs_pos=True,
    )
    toks = torch.randint(0, 10, (4, 6))
    logits = model(toks)
    assert logits.shape == (4, 6, 48)
    assert model.pos_emb is None

    names = [f"t{i}" for i in range(10)]
    probe = probe_transformer_internals(model, toks, names, n=4, q=1)
    assert "attn" in probe["layers"][0]
    assert probe["layers"][0]["attn"]["mode"] == "geo"
    assert probe["layers"][0]["attn"]["use_rotor_pos"] is True
    assert len(probe["layers"][0]["attn"]["rotor_freqs"]) == 2
    assert "spacetime" in probe["layers"][0]["attn"]["q"]

    md = format_internal_probe_markdown(probe, title="Clifford Attention Probe Test")
    assert "Cl(3, 1)" in md
    assert "Rotor-RoPE" in md
    assert "Live `[Q, C]` commutator ratio" in md

