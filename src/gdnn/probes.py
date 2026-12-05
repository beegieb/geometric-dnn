"""Clifford-native interpretability probes for multivector representations in Cl(n, 0)^H.

Provides diagnostics that have no direct analogue in standard R^N networks:
- Grade energy spectra & even/odd parity balance (rotors vs. vectors/reflections)
- Versor / rotor residual (how close learned embeddings or weights are to orthogonal transforms)
- Non-commutativity ratio (commutator vs. anticommutator energy)
- Head-level grade specialization entropy
- 3D vector & right-handed bivector axis extraction for Cl(3, 0) visualisations
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .algebra import Algebra
from .blades import grades


@torch.no_grad()
def grade_energy(x: Tensor, n: int, eps: float = 1e-12) -> Tensor:
    """Fraction of squared norm in each grade ``k = 0..n`` along the last axis.

    x: (..., 2**n) -> returns (..., n + 1) summing to 1 where ||x|| > 0.
    """
    dim = 1 << n
    if x.shape[-1] != dim:
        raise ValueError(f"expected last dim {dim} for Cl({n}, 0), got {x.shape[-1]}")
    g = torch.from_numpy(grades(n)).to(x.device)
    sq = x.float().pow(2)
    energies = [sq[..., g == k].sum(dim=-1) for k in range(n + 1)]
    stacked = torch.stack(energies, dim=-1)
    total = stacked.sum(dim=-1, keepdim=True).clamp_min(eps)
    return stacked / total


@torch.no_grad()
def even_energy_fraction(x: Tensor, n: int) -> Tensor:
    """Fraction of energy in even grades (0, 2, 4, ...) — the spinor/rotor subalgebra."""
    ge = grade_energy(x, n)
    return ge[..., 0::2].sum(dim=-1)


@torch.no_grad()
def versor_residual(x: Tensor, alg: Algebra, eps: float = 1e-12) -> Tensor:
    """Relative non-scalar residual of ``x * reverse(x)`` in ``[0, 1]``.

    Equals 0 iff ``x * reverse(x)`` is purely scalar (satisfied by every versor: rotors,
    reflections, and products of invertible vectors). Lower than the Gaussian baseline indicates
    spontaneous organisation into orthogonal geometric transformations.
    """
    xf = x.float()
    prod = alg.gp(xf, alg.reverse(xf))
    total_norm = prod.norm(dim=-1).clamp_min(eps)
    non_scalar_norm = prod[..., 1:].norm(dim=-1)
    return non_scalar_norm / total_norm


@torch.no_grad()
def commutator_ratio(a: Tensor, b: Tensor, alg: Algebra, eps: float = 1e-12) -> Tensor:
    """``||[a, b]|| / (||[a, b]|| + ||{a, b}||)`` in ``[0, 1]`` for ``[a,b]=ab-ba``, ``{a,b}=ab+ba``."""
    af, bf = a.float(), b.float()
    ab = alg.gp(af, bf)
    ba = alg.gp(bf, af)
    comm = (ab - ba).norm(dim=-1)
    anti = (ab + ba).norm(dim=-1)
    return comm / (comm + anti + eps)


@torch.no_grad()
def pairwise_commutator_ratio(embeddings: Tensor, alg: Algebra, max_tokens: int = 64) -> Tensor:
    """Mean pairwise non-commutativity ratio per head for embeddings ``(V, H, 2**n)`` -> ``(H,)``."""
    v = embeddings.shape[0]
    if v > max_tokens:
        idx = torch.linspace(0, v - 1, max_tokens, device=embeddings.device).long()
        emb = embeddings[idx]
    else:
        emb = embeddings
    # Compare every pair (i < j) across all heads in parallel.
    a = emb[:, None, :, :]  # (V, 1, H, D)
    b = emb[None, :, :, :]  # (1, V, H, D)
    ratios = commutator_ratio(a, b, alg)  # (V, V, H)
    v_eff = emb.shape[0]
    tri = torch.triu(torch.ones(v_eff, v_eff, dtype=torch.bool, device=emb.device), diagonal=1)
    return ratios[tri].mean(dim=0)


@torch.no_grad()
def head_grade_specialization(x: Tensor, n: int, eps: float = 1e-12) -> dict[str, Tensor]:
    """Mean grade profile ``(H, n+1)`` and normalised grade entropy ``(H,)`` in ``[0, 1]``.

    Input ``x`` has shape ``(..., H, 2**n)``. Entropy 0 means a head concentrates all energy in a
    single grade; entropy 1 means uniform energy across all ``n + 1`` grades.
    """
    ge = grade_energy(x, n)  # (..., H, n + 1)
    reduce_dims = tuple(range(ge.ndim - 2))
    profile = ge.mean(dim=reduce_dims) if reduce_dims else ge  # (H, n + 1)
    p = profile.clamp_min(eps)
    entropy = -(p * p.log()).sum(dim=-1) / math.log(n + 1)
    return {"profile": profile, "entropy": entropy}


@torch.no_grad()
def extract_3d_geometry(embeddings: Tensor) -> dict[str, np.ndarray]:
    """Extracts 3D interpretable components from ``Cl(3, 0)^H`` embeddings ``(V, H, 8)``.

    Bitmask blade order in Cl(3, 0):
        0: 1 (scalar)
        1, 2, 4: e1, e2, e3 (grade-1 3D vector)
        6, 5, 3: e2e3, e1e3, e1e2 (grade-2 bivector; right-handed dual axis is (e2e3, -e1e3, e1e2))
        7: e1e2e3 (pseudoscalar)
    """
    if embeddings.shape[-1] != 8:
        raise ValueError(f"3D geometry extraction requires Cl(3, 0) (dim=8), got {embeddings.shape[-1]}")
    e = embeddings.detach().float().cpu().numpy()
    scalar = e[..., 0]
    vector_3d = np.stack([e[..., 1], e[..., 2], e[..., 4]], axis=-1)
    bivector_axis_3d = np.stack([e[..., 6], -e[..., 5], e[..., 3]], axis=-1)
    pseudoscalar = e[..., 7]
    return {
        "scalar": scalar,
        "vector_3d": vector_3d,
        "bivector_axis_3d": bivector_axis_3d,
        "pseudoscalar": pseudoscalar,
    }


@torch.no_grad()
def spacetime_metrics(x: Tensor, p: int, q: int, eps: float = 1e-12) -> dict[str, float]:
    """Minkowski causal & boost-vs-rotation diagnostics for 4D spacetime ``Cl(3, 1)`` or ``Cl(1, 3)``.

    Returns:
    - ``timelike_axis_energy``: share of grade-1 energy on the unique time axis (Gaussian baseline 0.25)
    - ``timelike_vector_frac``: fraction of grade-1 vectors inside the time cone (Gaussian baseline ~0.16)
    - ``mean_null_proximity``: ``1 - mean(|v^2_mink| / ||v||_2^2)`` in ``[0, 1]`` (1 = pure light cone)
    - ``boost_bivector_frac``: share of grade-2 energy in hyperbolic boost planes (B^2 > 0) vs spatial
      rotation planes (B^2 < 0) (Gaussian baseline 0.50)
    """
    if (p, q) not in ((3, 1), (1, 3)):
        return {}
    xf = x.float()
    if (p, q) == (3, 1):
        time_idx, space_idx = 8, [1, 2, 4]
        boost_idx, rot_idx = [9, 10, 12], [3, 5, 6]
    else:  # (1, 3): e1 (+1) is time, e2,e3,e4 (-1) are space
        time_idx, space_idx = 1, [2, 4, 8]
        boost_idx, rot_idx = [3, 5, 9], [6, 10, 12]

    t_sq = xf[..., time_idx].pow(2)
    s_sq = xf[..., space_idx].pow(2).sum(dim=-1)
    v_tot = (t_sq + s_sq).clamp_min(eps)
    timelike_axis = float((t_sq / v_tot).mean().item())
    timelike_frac = float((t_sq > s_sq).float().mean().item())
    interval_ratio = (s_sq - t_sq).abs() / v_tot
    null_prox = float((1.0 - interval_ratio).mean().item())

    b_sq = xf[..., boost_idx].pow(2).sum(dim=-1)
    r_sq = xf[..., rot_idx].pow(2).sum(dim=-1)
    biv_tot = (b_sq + r_sq).clamp_min(eps)
    boost_frac = float((b_sq / biv_tot).mean().item())

    return {
        "timelike_axis_energy": round(timelike_axis, 4),
        "timelike_vector_frac": round(timelike_frac, 4),
        "mean_null_proximity": round(null_prox, 4),
        "boost_bivector_frac": round(boost_frac, 4),
    }


def _random_versor_baseline(n: int, q: int = 0, samples: int = 4096, seed: int = 0) -> float:
    """Empirical mean versor residual of i.i.d. N(0, 1) multivectors in Cl(n - q, q)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(samples, 1 << n, generator=gen)
    return float(versor_residual(x, Algebra(n, q=q)).mean().item())


@torch.no_grad()
def summarize_token_embeddings(
    embeddings: Tensor,
    token_names: list[str],
    n: int,
    groups: Mapping[str, list[int]] | None = None,
    q: int = 0,
) -> dict:
    """Produces a complete JSON-serialisable Clifford diagnostic summary for ``(V, H, 2**n)``."""
    device = embeddings.device
    alg = Algebra(n, q=q).to(device)
    p = n - q
    emb = embeddings.detach().float()
    v, heads, dim = emb.shape
    assert dim == 1 << n

    ge = grade_energy(emb, n)  # (V, H, n + 1)
    even = even_energy_fraction(emb, n)  # (V, H)
    vres = versor_residual(emb, alg)  # (V, H)
    head_spec = head_grade_specialization(emb, n)
    comm_by_head = pairwise_commutator_ratio(emb, alg)

    # Weight head averages by each head's squared norm for a token so dead heads don't dilute signal.
    head_weights = emb.pow(2).sum(dim=-1).clamp_min(1e-12)  # (V, H)
    head_weights = head_weights / head_weights.sum(dim=-1, keepdim=True)

    tok_grade = (ge * head_weights.unsqueeze(-1)).sum(dim=1)  # (V, n + 1)
    tok_even = (even * head_weights).sum(dim=1)  # (V,)
    tok_versor = (vres * head_weights).sum(dim=1)  # (V,)

    per_token = []
    for idx, name in enumerate(token_names):
        per_token.append(
            {
                "token": name,
                "grade_energy": [round(float(x), 4) for x in tok_grade[idx].tolist()],
                "even_fraction": round(float(tok_even[idx].item()), 4),
                "versor_residual": round(float(tok_versor[idx].item()), 4),
                "norm": round(float(emb[idx].norm().item()), 4),
            }
        )

    group_summary = {}
    if groups:
        for gname, indices in groups.items():
            if not indices:
                continue
            idx_t = torch.tensor(indices, device=device, dtype=torch.long)
            entry = {
                "count": len(indices),
                "grade_energy": [round(float(x), 4) for x in tok_grade[idx_t].mean(dim=0).tolist()],
                "even_fraction": round(float(tok_even[idx_t].mean().item()), 4),
                "versor_residual": round(float(tok_versor[idx_t].mean().item()), 4),
            }
            if (p, q) in ((3, 1), (1, 3)):
                entry["spacetime"] = spacetime_metrics(emb[idx_t], p, q)
            group_summary[gname] = entry

    out = {
        "n": n,
        "p": p,
        "q": q,
        "heads": heads,
        "vocab": v,
        "global": {
            "grade_energy": [round(float(x), 4) for x in tok_grade.mean(dim=0).tolist()],
            "even_fraction": round(float(tok_even.mean().item()), 4),
            "versor_residual": round(float(tok_versor.mean().item()), 4),
            "random_versor_baseline": round(_random_versor_baseline(n, q=q), 4),
            "mean_commutator_ratio": round(float(comm_by_head.mean().item()), 4),
            "mean_head_grade_entropy": round(float(head_spec["entropy"].mean().item()), 4),
            **({"spacetime": spacetime_metrics(emb, p, q)} if (p, q) in ((3, 1), (1, 3)) else {}),
        },
        "heads_summary": [
            {
                "head": h,
                "grade_energy": [round(float(x), 4) for x in head_spec["profile"][h].tolist()],
                "grade_entropy": round(float(head_spec["entropy"][h].item()), 4),
                "commutator_ratio": round(float(comm_by_head[h].item()), 4),
            }
            for h in range(heads)
        ],
        "groups": group_summary,
        "tokens": per_token,
    }

    if n == 3:
        geom = extract_3d_geometry(emb)
        # Keep head-0..min(H,4) 3D coords lightweight, plus mean-norm top head for quick plotting.
        biv_norms = np.linalg.norm(geom["bivector_axis_3d"], axis=-1).mean(axis=0)  # (H,)
        vec_norms = np.linalg.norm(geom["vector_3d"], axis=-1).mean(axis=0)  # (H,)
        out["geometry_3d"] = {
            "top_vector_head": int(np.argmax(vec_norms)),
            "top_bivector_head": int(np.argmax(biv_norms)),
            "vector_3d": np.round(geom["vector_3d"], 4).tolist(),
            "bivector_axis_3d": np.round(geom["bivector_axis_3d"], 4).tolist(),
            "angles_3d": summarize_3d_angles(geom, token_names),
        }
    return out


def summarize_3d_angles(geom: dict[str, np.ndarray], token_names: list[str]) -> dict:
    """Computes 3D cosine angles (degrees) for notable token pairs in the strongest vector/bivector heads.

    Checks canonical 3D pairs when present in ``token_names``:
    - Inverse pairs: ``rot_x+`` vs ``rot_x-`` (expect ~180 deg if opposite bivectors), ``+x`` vs ``-x``
    - Orthogonal pairs: ``rot_x+`` vs ``rot_y+`` / ``rot_z+``, ``flip_x`` vs ``flip_y`` / ``flip_z``
    """
    name_to_idx = {name: i for i, name in enumerate(token_names)}

    def _pair_angles(vecs_v_h_3: np.ndarray, pairs: list[tuple[str, str]]) -> dict:
        # Center within the participating token subset to remove shared bias / positional offsets,
        # then pick top-5 heads by mean L2 norm across those tokens.
        present = [(a, b) for a, b in pairs if a in name_to_idx and b in name_to_idx]
        if not present:
            return {}
        tok_ids = sorted({name_to_idx[t] for pair in present for t in pair})
        centered = vecs_v_h_3.copy()
        centered[tok_ids] = centered[tok_ids] - centered[tok_ids].mean(axis=0, keepdims=True)
        sub = centered[tok_ids]  # (K, H, 3)
        head_energy = np.linalg.norm(sub, axis=-1).mean(axis=0)  # (H,)
        top_heads = np.argsort(-head_energy)[: min(5, len(head_energy))]

        per_head = []
        for h in top_heads:
            ang_map = {}
            for a, b in present:
                va = centered[name_to_idx[a], h]
                vb = centered[name_to_idx[b], h]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if na < 1e-8 or nb < 1e-8:
                    deg = float("nan")
                else:
                    cos = float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
                    deg = math.degrees(math.acos(cos))
                ang_map[f"{a} vs {b}"] = round(deg, 1) if not math.isnan(deg) else None
            per_head.append({"head": int(h), "mean_norm": round(float(head_energy[h]), 4), "angles_deg": ang_map})
        return {"top_heads": per_head}

    rot_inv_pairs = [("rot_x+", "rot_x-"), ("rot_y+", "rot_y-"), ("rot_z+", "rot_z-")]
    rot_orth_pairs = [("rot_x+", "rot_y+"), ("rot_y+", "rot_z+"), ("rot_x+", "rot_z+")]
    flip_orth_pairs = [("flip_x", "flip_y"), ("flip_y", "flip_z"), ("flip_x", "flip_z")]
    axis_inv_pairs = [("+x", "-x"), ("+y", "-y"), ("+z", "-z")]
    axis_orth_pairs = [("+x", "+y"), ("+y", "+z"), ("+x", "+z")]

    return {
        "bivector_rot_inverse": _pair_angles(geom["bivector_axis_3d"], rot_inv_pairs),
        "bivector_rot_orthogonal": _pair_angles(geom["bivector_axis_3d"], rot_orth_pairs),
        "vector_flip_orthogonal": _pair_angles(geom["vector_3d"], flip_orth_pairs),
        "vector_axis_inverse": _pair_angles(geom["vector_3d"], axis_inv_pairs),
        "vector_axis_orthogonal": _pair_angles(geom["vector_3d"], axis_orth_pairs),
    }


@torch.no_grad()
def probe_transformer_internals(
    model: torch.nn.Module,
    tokens: Tensor,
    token_names: list[str],
    n: int,
    groups: Mapping[str, list[int]] | None = None,
    q: int = 0,
) -> dict:
    """Probes live multivector activations inside every Transformer block on a batch of ``tokens``.

    For each block, records:
    - Residual stream after the block, shaped as ``Cl(p, q)^H``
    - For ``GeoGLUFFN`` blocks: the pre-product multivector pairs ``(u, v)`` and product ``u * v``
      (grade energy, versor residual, live commutator ratio, Minkowski spacetime metrics when
      ``(p, q) in {(3, 1), (1, 3)}``, plus per-token-conditioned and static projections)
    - For ``CliffordLinearFFN`` blocks: the pre-activation multivector ``h = up(x)`` and per-token means
    """
    model.eval()
    device = next(model.parameters()).device
    p_sig = n - q
    alg = Algebra(n, q=q).to(device)
    dim = 1 << n
    rand_vres = round(_random_versor_baseline(n, q=q), 4)

    # Also compute empirical random Gaussian commutator baseline for Cl(p, q).
    gen = torch.Generator().manual_seed(17)
    ra, rb = torch.randn(2048, dim, generator=gen), torch.randn(2048, dim, generator=gen)
    rand_comm = round(float(commutator_ratio(ra, rb, Algebra(n, q=q)).mean().item()), 4)

    x_tok = tokens.to(device)
    b, t = x_tok.shape
    x = model.tok_emb(x_tok)
    if getattr(model, "pos_emb", None) is not None:
        pos = torch.arange(t, device=device)
        x = x + model.pos_emb(pos)
    flat_toks = x_tok.reshape(-1)  # (B * T,)
    vocab = len(token_names)

    def _token_conditional_means(act_b_t_h_d: Tensor) -> tuple[Tensor, list[int]]:
        """Mean multivector per token id across all occurrences in the batch -> ``(V, H, D)``."""
        flat = act_b_t_h_d.reshape(-1, act_b_t_h_d.shape[-2], dim)
        h_cnt = flat.shape[1]
        means = torch.zeros(vocab, h_cnt, dim, device=device, dtype=torch.float32)
        counts = []
        for tid in range(vocab):
            mask = flat_toks == tid
            cnt = int(mask.sum().item())
            counts.append(cnt)
            if cnt > 0:
                means[tid] = flat[mask].float().mean(dim=0)
        return means, counts

    def _act_stats(act: Tensor) -> dict:
        ge = grade_energy(act, n).mean(dim=tuple(range(act.ndim - 1)))
        even = even_energy_fraction(act, n).mean().item()
        vres = versor_residual(act, alg).mean().item()
        st = {
            "grade_energy": [round(float(v), 4) for v in ge.tolist()],
            "even_fraction": round(float(even), 4),
            "versor_residual": round(float(vres), 4),
        }
        if (p_sig, q) in ((3, 1), (1, 3)):
            st["spacetime"] = spacetime_metrics(act, p_sig, q)
        return st

    layers_out = []
    for layer_idx, blk in enumerate(model.blocks):
        layer_entry: dict = {"layer": layer_idx, "ffn_type": type(blk.ffn).__name__}
        norm1_x = blk.norm1(x)
        if hasattr(blk.attn, "forward_with_intermediates"):
            attn_out, a_inter = blk.attn.forward_with_intermediates(norm1_x)
            q_mv, c_mv = a_inter["q"], a_inter["context"]
            attn_comm = commutator_ratio(q_mv, c_mv, alg)
            pair_w_a = (q_mv.pow(2).sum(-1) * c_mv.pow(2).sum(-1)).sqrt().clamp_min(1e-12)
            w_attn_comm = (attn_comm * pair_w_a).sum() / pair_w_a.sum()
            attn_entry: dict = {
                "mode": getattr(blk.attn, "mode", "std"),
                "use_rotor_pos": bool(getattr(blk.attn, "use_rotor_pos", False)),
                "live_commutator_ratio": round(float(attn_comm.mean().item()), 4),
                "weighted_commutator_ratio": round(float(w_attn_comm.item()), 4),
                "q": _act_stats(q_mv),
                "k": _act_stats(a_inter["k"]),
                "v": _act_stats(a_inter["v"]),
                "context": _act_stats(c_mv),
                "composed": _act_stats(a_inter["composed"]),
            }
            if getattr(blk.attn, "rotor_pos", None) is not None:
                freqs = blk.attn.rotor_pos.bivector.detach().float().norm(dim=-1).cpu().tolist()
                attn_entry["rotor_freqs"] = [round(float(f), 4) for f in freqs]
            if getattr(blk.attn, "res_gate", None) is not None:
                gates = torch.sigmoid(blk.attn.res_gate.detach().float()).cpu().tolist()
                attn_entry["res_gate_g"] = [round(float(g), 4) for g in gates]
                attn_entry["res_gate_mean"] = round(float(sum(gates) / max(len(gates), 1)), 4)
                attn_entry["res_gate_min"] = round(float(min(gates)), 4)
                attn_entry["res_gate_max"] = round(float(max(gates)), 4)
            layer_entry["attn"] = attn_entry
            x = x + attn_out
        else:
            x = x + blk.attn(norm1_x)
        normed = blk.norm2(x)
        ffn = blk.ffn

        if hasattr(ffn, "prod") and hasattr(ffn, "w12"):
            # GeoGLUFFN: inspect pre-product multivectors (u, v) and their product p = prod(u, v).
            uv = ffn.w12(normed).reshape(b, t, 2, ffn.ff_heads, dim)
            u, v = uv.unbind(dim=-3)
            if getattr(ffn, "mode", None) == "silu":
                u = torch.nn.functional.silu(u)
            p = ffn.prod(u, v)
            ffn_out = ffn.w3(p.reshape(b, t, ffn.ff_heads * dim))

            live_comm = commutator_ratio(u, v, alg)  # (B, T, H_ff)
            # Energy-weighted commutator ratio across heads so active heads dominate.
            pair_w = (u.pow(2).sum(-1) * v.pow(2).sum(-1)).sqrt().clamp_min(1e-12)
            weighted_comm = (live_comm * pair_w).sum() / pair_w.sum()

            layer_entry["u"] = _act_stats(u)
            layer_entry["v"] = _act_stats(v)
            layer_entry["product"] = _act_stats(p)
            layer_entry["live_commutator_ratio"] = round(float(live_comm.mean().item()), 4)
            layer_entry["weighted_commutator_ratio"] = round(float(weighted_comm.item()), 4)

            # Token-conditioned multivector probes on u and v!
            u_tok, _ = _token_conditional_means(u)
            v_tok, _ = _token_conditional_means(v)
            layer_entry["u_by_token"] = summarize_token_embeddings(u_tok, token_names, n, groups=groups, q=q)
            layer_entry["v_by_token"] = summarize_token_embeddings(v_tok, token_names, n, groups=groups, q=q)

            # Also static direct token projection: w12(norm2(tok_emb))!
            tok_normed = blk.norm2(model.tok_emb.weight)
            uv_static = ffn.w12(tok_normed).reshape(vocab, 2, ffn.ff_heads, dim)
            layer_entry["u_static"] = summarize_token_embeddings(uv_static[:, 0], token_names, n, groups=groups, q=q)
            layer_entry["v_static"] = summarize_token_embeddings(uv_static[:, 1], token_names, n, groups=groups, q=q)

        elif hasattr(ffn, "up") and hasattr(ffn, "act") and hasattr(ffn, "down"):
            # CliffordLinearFFN
            h_pre = ffn.up(normed).reshape(b, t, ffn.ff_heads, dim)
            h_post = ffn.act(h_pre).reshape(b, t, ffn.ff_heads, dim)
            ffn_out = ffn.down(h_post).reshape(b, t, -1)

            layer_entry["pre_act"] = _act_stats(h_pre)
            layer_entry["post_act"] = _act_stats(h_post)
            h_tok, _ = _token_conditional_means(h_pre)
            layer_entry["h_by_token"] = summarize_token_embeddings(h_tok, token_names, n, groups=groups, q=q)
        else:
            ffn_out = ffn(normed)

        x = x + ffn_out
        resid_h = x.reshape(b, t, model.heads, dim)
        layer_entry["residual"] = _act_stats(resid_h)
        resid_tok, _ = _token_conditional_means(resid_h)
        layer_entry["residual_by_token"] = summarize_token_embeddings(resid_tok, token_names, n, groups=groups, q=q)
        layers_out.append(layer_entry)

    return {
        "n": n,
        "p": p_sig,
        "q": q,
        "random_versor_baseline": rand_vres,
        "random_commutator_baseline": rand_comm,
        "embedding_probe": summarize_token_embeddings(model.token_multivectors(), token_names, n, groups=groups, q=q),
        "layers": layers_out,
    }


def format_internal_probe_markdown(probe: dict, title: str = "Internal Clifford Probe") -> str:
    """Formats a ``probe_transformer_internals`` dict into a crisp Markdown report."""
    n = probe["n"]
    q = int(probe.get("q", 0))
    p = int(probe.get("p", n - q))
    grade_hdr = " | ".join(f"G{k}" for k in range(n + 1))
    sep = " | ".join(["---:"] * (n + 1))
    lines = [
        f"# {title}",
        "",
        f"- Random Gaussian baselines (`Cl({p}, {q})`): versor residual `{probe['random_versor_baseline']:.3f}`, "
        f"commutator ratio `{probe['random_commutator_baseline']:.3f}`",
        "",
    ]

    for layer in probe["layers"]:
        li = layer["layer"]
        lines.append(f"## Layer {li} (`{layer['ffn_type']}`)")
        if "attn" in layer:
            ad = layer["attn"]
            rope_tag = " + Rotor-RoPE" if ad.get("use_rotor_pos") else ""
            lines.append(
                f"### Layer {li} Attention (`{ad['mode']}`{rope_tag}) — "
                f"Live `[Q, C]` commutator ratio: mean `{ad['live_commutator_ratio']:.3f}`, "
                f"weighted `{ad['weighted_commutator_ratio']:.3f}` (random `{probe['random_commutator_baseline']:.3f}`)"
            )
            if "rotor_freqs" in ad:
                fstr = ", ".join(f"{f:.3f}" for f in ad["rotor_freqs"])
                lines.append(f"- Learned rotor bivector frequencies `||B_h||`: `[{fstr}]`")
            if "res_gate_g" in ad:
                gstr = ", ".join(f"{g:.3f}" for g in ad["res_gate_g"])
                lines.append(
                    f"- Learned blend gates `g_h = σ(γ_h)` (0=copy, 1=geo; mean=`{ad['res_gate_mean']:.3f}`, "
                    f"range=`[{ad['res_gate_min']:.3f}, {ad['res_gate_max']:.3f}]`): `[{gstr}]`"
                )
            has_st_a = "spacetime" in ad.get("q", {})
            st_hdr_a = " | TimeAxis | TimeCone | NullProx | BoostBiv" if has_st_a else ""
            st_sep_a = " | ---: | ---: | ---: | ---:" if has_st_a else ""
            lines.append(f"| Attn Stream | {grade_hdr} | Even | Versor Res{st_hdr_a} |")
            lines.append(f"| :--- | {sep} | ---: | ---:{st_sep_a} |")
            for key in ("q", "k", "v", "context", "composed"):
                st = ad[key]
                gcols = " | ".join(f"{x:.3f}" for x in st["grade_energy"])
                if has_st_a and "spacetime" in st:
                    sm = st["spacetime"]
                    st_cols = (
                        f" | {sm['timelike_axis_energy']:.3f} | {sm['timelike_vector_frac']:.3f} "
                        f"| {sm['mean_null_proximity']:.3f} | {sm['boost_bivector_frac']:.3f}"
                    )
                else:
                    st_cols = ""
                lines.append(f"| `{key}` | {gcols} | {st['even_fraction']:.3f} | {st['versor_residual']:.3f}{st_cols} |")
            lines.append("")

        if "live_commutator_ratio" in layer:
            lines.append(
                f"- Live `GeoGLU` commutator ratio: mean `{layer['live_commutator_ratio']:.3f}`, "
                f"energy-weighted `{layer['weighted_commutator_ratio']:.3f}` "
                f"(random baseline `{probe['random_commutator_baseline']:.3f}`)"
            )
            has_st = "spacetime" in layer.get("u", {})
            st_hdr = " | TimeAxis | TimeCone | NullProx | BoostBiv" if has_st else ""
            st_sep = " | ---: | ---: | ---: | ---:" if has_st else ""
            lines.append(f"| Stream | {grade_hdr} | Even | Versor Res{st_hdr} |")
            lines.append(f"| :--- | {sep} | ---: | ---:{st_sep} |")
            for key in ("u", "v", "product", "residual"):
                st = layer[key]
                gcols = " | ".join(f"{x:.3f}" for x in st["grade_energy"])
                if has_st and "spacetime" in st:
                    sm = st["spacetime"]
                    st_cols = (
                        f" | {sm['timelike_axis_energy']:.3f} | {sm['timelike_vector_frac']:.3f} "
                        f"| {sm['mean_null_proximity']:.3f} | {sm['boost_bivector_frac']:.3f}"
                    )
                else:
                    st_cols = ""
                lines.append(f"| `{key}` | {gcols} | {st['even_fraction']:.3f} | {st['versor_residual']:.3f}{st_cols} |")
            lines.append("")

            # Show token-group breakdown for contextual u_by_token & v_by_token
            for subkey in ("u_by_token", "v_by_token"):
                sub = layer[subkey]
                if sub["groups"]:
                    lines.append(f"### Layer {li} `{subkey}` Token Groups")
                    lines.append(f"| Group | {grade_hdr} | Even | Versor Res |")
                    lines.append(f"| :--- | {sep} | ---: | ---: |")
                    for gname, vals in sub["groups"].items():
                        gcols = " | ".join(f"{x:.3f}" for x in vals["grade_energy"])
                        lines.append(
                            f"| `{gname}` | {gcols} | {vals['even_fraction']:.3f} | {vals['versor_residual']:.3f} |"
                        )
                    lines.append("")
                if "geometry_3d" in sub and sub["geometry_3d"].get("angles_3d"):
                    ang = sub["geometry_3d"]["angles_3d"]
                    for cat, payload in ang.items():
                        heads = payload.get("top_heads", [])
                        if heads:
                            top = heads[0]
                            pairs_str = ", ".join(f"{k}: {v}°" for k, v in top["angles_deg"].items())
                            lines.append(
                                f"- Layer {li} `{subkey}` `{cat}` (head {top['head']}, norm={top['mean_norm']:.3f}): {pairs_str}"
                            )
                    lines.append("")
        elif "pre_act" in layer:
            lines.append(f"| Stream | {grade_hdr} | Even | Versor Res |")
            lines.append(f"| :--- | {sep} | ---: | ---: |")
            for key in ("pre_act", "post_act", "residual"):
                st = layer[key]
                gcols = " | ".join(f"{x:.3f}" for x in st["grade_energy"])
                lines.append(f"| `{key}` | {gcols} | {st['even_fraction']:.3f} | {st['versor_residual']:.3f} |")
            lines.append("")
        else:
            st = layer["residual"]
            gcols = " | ".join(f"{x:.3f}" for x in st["grade_energy"])
            lines.append(f"- Residual grade energy: `[{gcols}]`, even `{st['even_fraction']:.3f}`, versor res `{st['versor_residual']:.3f}`")
            lines.append("")

    return "\n".join(lines)


def format_probe_markdown(summary: dict, title: str = "Clifford Representation Probe") -> str:
    """Formats a ``summarize_token_embeddings`` dict into a concise Markdown report."""
    n = summary["n"]
    q = int(summary.get("q", 0))
    p = int(summary.get("p", n - q))
    g = summary["global"]
    grade_hdr = " | ".join(f"G{k}" for k in range(n + 1))
    sep = " | ".join(["---:"] * (n + 1))

    lines = [
        f"## {title}",
        "",
        f"- Algebra: `Cl({p}, {q})` × `{summary['heads']}` heads (`vocab={summary['vocab']}`)",
        f"- Global grade energy: `[{', '.join(f'{v:.3f}' for v in g['grade_energy'])}]` "
        f"(even fraction `{g['even_fraction']:.3f}`)",
        f"- Versor residual: `{g['versor_residual']:.3f}` (random Gaussian baseline `{g['random_versor_baseline']:.3f}`)",
        f"- Mean pairwise commutator ratio: `{g['mean_commutator_ratio']:.3f}` | "
        f"head grade entropy: `{g['mean_head_grade_entropy']:.3f}`",
        "",
    ]

    if summary["groups"]:
        lines.append("### Token Groups")
        lines.append(f"| Group | Count | {grade_hdr} | Even | Versor Res |")
        lines.append(f"| :--- | ---: | {sep} | ---: | ---: |")
        for gname, vals in summary["groups"].items():
            gcols = " | ".join(f"{x:.3f}" for x in vals["grade_energy"])
            lines.append(
                f"| `{gname}` | {vals['count']} | {gcols} | {vals['even_fraction']:.3f} | {vals['versor_residual']:.3f} |"
            )
        lines.append("")

    lines.append("### Head Specialisation")
    lines.append(f"| Head | {grade_hdr} | Entropy | Comm Ratio |")
    lines.append(f"| ---: | {sep} | ---: | ---: |")
    for h in summary["heads_summary"]:
        gcols = " | ".join(f"{x:.3f}" for x in h["grade_energy"])
        lines.append(
            f"| {h['head']} | {gcols} | {h['grade_entropy']:.3f} | {h['commutator_ratio']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
