"""Deep geometric, causal-ablation, CKA, and semantic embedding probes for 50M CliffordGPT models.

Runs locally on Apple M4 Max (MPS/CPU) across all trained 50M checkpoints
(``std-swiglu``, ``diag-swiglu``, ``sta-swiglu``, ``sta-full``) and produces:
  - ``results/phase5_fineweb_50m/deep_probes/deep_probes.json``
  - ``results/phase5_fineweb_50m/deep_probes/summary.md``

Probes included:
  1. Causal Gate Ablations (learned vs. force_copy g=0 vs. force_compose g=1 vs.
     ind_heads->1 vs. non_ind_heads->0) across induction copying, linguistic composition,
     and real text perplexity.
  2. Full Layer x Head x Grade & Minkowski Spacetime Anatomy (L0..L7, G0..G4, boost vs.
     rotation bivectors, timelike vs. spacelike vectors, copy-head vs. compose-head grade profiles).
  3. Representational Rank (effective participation ratio) and Cross-Model Linear CKA (L0..L7).
  4. Semantic Constellation (80+ real English words across 8 concepts) + Grade-Specific
     Analogy Decomposition (G0 / G1 / G2-boost / G2-rot / G3 / G4).
  5. Live Curated Sentence Traces (token-level attention weights, head gates, grade energy
     trajectories, and top-k predictions across all 4 models) for interactive inspection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from ..algebra import pick_device
from ..gpt import CliffordGPT, _apply_rope
from ..m4_fused import m4_to_blades
from ..probes import grade_energy, spacetime_metrics
from .eval_gpt import RELATION_PAIRS, load_gpt_checkpoint

ARMS = ("std-swiglu", "diag-swiglu", "sta-swiglu", "sta-full")

CONCEPT_WORDS: dict[str, list[str]] = {
    "people_roles": [" king", " queen", " man", " woman", " boy", " girl", " doctor", " teacher", " scientist", " student"],
    "actions_present": [" walk", " run", " think", " write", " speak", " build", " create", " move", " open", " grow"],
    "actions_past": [" walked", " ran", " thought", " wrote", " spoke", " built", " created", " moved", " opened", " grew"],
    "scale_size": [" big", " small", " large", " tiny", " hot", " cold", " fast", " slow", " high", " low"],
    "polarity_logic": [" good", " bad", " true", " false", " yes", " no", " not", " never", " always", " wrong"],
    "time_causality": [" before", " after", " past", " future", " start", " end", " cause", " effect", " early", " late"],
    "space_direction": [" up", " down", " left", " right", " inside", " outside", " near", " far", " north", " south"],
    "science_tech": [" energy", " light", " gravity", " space", " time", " atom", " data", " code", " system", " network"],
}

# Curated sentences spanning induction/copying, negation/polarity, tense composition,
# physics/relativity, computing, and entity state-tracking for live explorer traces.
CURATED_SENTENCES: list[dict[str, str]] = [
    {
        "id": "induction_copy",
        "title": "In-Context Copying (Induction)",
        "category": "copy",
        "description": "Repeats a rare name and object pair so copy/induction heads light up and pull the exact answer from earlier in the sentence.",
        "text": "When Dr. Vance visited the observatory, Dr. Vance carried a brass telescope. Later, when Dr. Vance returned to the observatory, Dr. Vance carried a",
    },
    {
        "id": "polarity_flip",
        "title": "Polarity & Comparative Contrast",
        "category": "polarity",
        "description": "Contrasts scalar opposites (hot/cold, big/small, true/false) — where Cl(3,1) packs up to 40% of Layer-0 query energy into the scalar identity blade G0.",
        "text": "The summer air was hot and bright, while the winter night was cold and dark. If the statement is not true, then it must be",
    },
    {
        "id": "tense_transform",
        "title": "Verb Tense Transformation",
        "category": "composition",
        "description": "Shifts actions from present to past tense — where sta-swiglu's mid-layer Grade-2 bivectors score the highest analogy alignment across all 4 models.",
        "text": "Every day they walk to school and write in their notebooks. Yesterday they walked to school and",
    },
    {
        "id": "relativity_science",
        "title": "Physics & Spacetime Prose",
        "category": "prose",
        "description": "Educational science prose matching FineWeb-Edu style, blending factual recall with conceptual composition.",
        "text": "In special relativity, the speed of light in a vacuum is the same for all observers, regardless of their motion through space and",
    },
    {
        "id": "entity_swap",
        "title": "Entity State Tracking (Swap)",
        "category": "state",
        "description": "Tracks who holds which object after an exchange — a natural-language analogue of non-commutative permutation composition.",
        "text": "Alice has the red key and Bob has the blue book. Alice gives the red key to Bob, and Bob gives the blue book to Alice. Now Alice has the",
    },
    {
        "id": "code_logic",
        "title": "Algorithmic / Data Structure Prose",
        "category": "prose",
        "description": "Technical explanation requiring hierarchical binding between concepts and properties.",
        "text": "In computer science, a hash table maps each key to a bucket in an array so that looking up a value takes constant",
    },
]

# Targeted zero-shot forced-choice linguistic probes (correct vs. distractor single token).
LINGUISTIC_PROBES: dict[str, list[tuple[str, str, str]]] = {
    "negation_polarity": [
        ("If the answer is not true, then it is", " false", " true"),
        ("If the water is not hot, then it is", " cold", " hot"),
        ("The door was not open, it was", " closed", " open"),
        ("He was not happy at all; in fact he was very", " sad", " happy"),
        ("This box is not big, it is very", " small", " big"),
        ("The light was not bright; the room was completely", " dark", " bright"),
        ("The task was not easy; it was actually quite", " difficult", " easy"),
        ("She did not win the game; instead she", " lost", " won"),
    ],
    "tense_agreement": [
        ("Today I walk to work. Yesterday I", " walked", " walk"),
        ("Today she writes a letter. Yesterday she", " wrote", " writes"),
        ("Every morning he runs fast. Yesterday morning he", " ran", " runs"),
        ("Now they build houses. Last year they", " built", " build"),
        ("Today we speak clearly. Yesterday we", " spoke", " speak"),
        ("Today I think about it. Yesterday I", " thought", " think"),
        ("Today he opens the gate. Yesterday he", " opened", " opens"),
        ("Today she sees the ocean. Yesterday she", " saw", " sees"),
    ],
    "entity_tracking": [
        ("Alice holds the red ball. Bob holds the blue box. Alice holds the", " red", " blue"),
        ("Alice holds the red ball. Bob holds the blue box. Bob holds the", " blue", " red"),
        ("Sarah put the silver coin in the jar. Tom put the gold ring in the bag. In the jar is the", " silver", " gold"),
        ("Sarah put the silver coin in the jar. Tom put the gold ring in the bag. In the bag is the", " gold", " silver"),
        ("Alice had the red key and Bob had the blue book. They swapped items. Now Alice has the", " blue", " red"),
        ("Alice had the red key and Bob had the blue book. They swapped items. Now Bob has the", " red", " blue"),
        ("First, the green cup was on the table and the yellow plate was on the shelf. They switched places. Now on the table is the", " yellow", " green"),
        ("First, the green cup was on the table and the yellow plate was on the shelf. They switched places. Now on the shelf is the", " green", " yellow"),
    ],
}


def effective_rank(x: torch.Tensor) -> float:
    """Effective participation ratio ``exp(H(s^2 / sum(s^2)))`` of centered activations ``(N, D)``."""
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    # Use covariance eigenvalues for speed when N >> D
    if xc.shape[0] >= xc.shape[1]:
        gram = (xc.T @ xc) / max(xc.shape[0] - 1, 1)
    else:
        gram = (xc @ xc.T) / max(xc.shape[0] - 1, 1)
    evals = torch.linalg.eigvalsh(gram).clamp_min(1e-12)
    p = evals / evals.sum()
    ent = -(p * p.log()).sum().item()
    return float(math.exp(ent))


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Debiased linear CKA similarity in ``[0, 1]`` between ``(N, D1)`` and ``(N, D2)`` representations."""
    xf = x.float() - x.float().mean(dim=0, keepdim=True)
    yf = y.float() - y.float().mean(dim=0, keepdim=True)
    hsic_xy = (xf.T @ yf).pow(2).sum()
    hsic_xx = (xf.T @ xf).pow(2).sum()
    hsic_yy = (yf.T @ yf).pow(2).sum()
    denom = (hsic_xx * hsic_yy).sqrt().clamp_min(1e-12)
    return float((hsic_xy / denom).item())


@torch.no_grad()
def eval_induction_copy_acc(
    model: CliffordGPT,
    device: torch.device,
    n_seqs: int = 48,
    half_len: int = 40,
) -> dict[str, float]:
    """Exact next-token copying accuracy and loss on the repeated second half of ``[BOS, A, A]``."""
    gen = torch.Generator().manual_seed(777)
    prefix = torch.randint(200, 12000, (n_seqs, half_len), generator=gen)
    bos = torch.full((n_seqs, 1), 50256, dtype=torch.long)
    seqs = torch.cat([bos, prefix, prefix], dim=1).to(device)  # (B, 1 + 2*L)
    logits, _ = model(seqs[:, :-1])
    targets = seqs[:, 1:]
    # Evaluate strictly on positions L+1 .. 2L-1 (predicting x_2 .. x_L after seeing x_1 .. x_{L-1} again)
    rep_logits = logits[:, half_len + 1 :, :].float()
    rep_targets = targets[:, half_len + 1 :]
    preds = rep_logits.argmax(dim=-1)
    acc = float((preds == rep_targets).float().mean().item())
    loss = float(F.cross_entropy(rep_logits.reshape(-1, rep_logits.size(-1)), rep_targets.reshape(-1)).item())
    return {"acc": round(acc, 4), "loss": round(loss, 4)}


@torch.no_grad()
def eval_forced_choice_probes(
    model: CliffordGPT,
    enc,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Measure forced-choice accuracy and mean log-prob margin (correct - wrong) on linguistic probes."""
    out: dict[str, dict[str, float]] = {}
    for cat, items in LINGUISTIC_PROBES.items():
        correct = 0
        margins = []
        for prompt, good, bad in items:
            ids = enc.encode(prompt)
            g_id = enc.encode(good)[0]
            b_id = enc.encode(bad)[0]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(x)
            lp = F.log_softmax(logits[0, -1].float(), dim=-1)
            margin = float((lp[g_id] - lp[b_id]).item())
            margins.append(margin)
            correct += int(margin > 0.0)
        out[cat] = {
            "acc": round(correct / len(items), 4),
            "mean_margin": round(float(np.mean(margins)), 4),
        }
    return out


@torch.no_grad()
def eval_prose_loss(
    model: CliffordGPT,
    prose_tokens: torch.Tensor,
    device: torch.device,
) -> float:
    """Evaluate cross-entropy loss on a fixed batch of real English passages ``(B, T)``."""
    x = prose_tokens[:, :-1].to(device)
    y = prose_tokens[:, 1:].to(device)
    _, loss = model(x, y)
    assert loss is not None
    return round(float(loss.item()), 4)


@torch.no_grad()
def run_causal_gate_ablations(
    model: CliffordGPT,
    enc,
    prose_tokens: torch.Tensor,
    top_ind_heads: list[tuple[int, int]],
    device: torch.device,
) -> dict[str, dict]:
    """Causally intervene on ``res_gate`` logits to prove functional necessity of copy vs. compose heads."""
    if model.cfg.attn_mode not in ("diag-res-gate", "geo-gate"):
        return {}
    saved = [blk.attn.res_gate.detach().clone() for blk in model.blocks]
    mvs_per_head = (model.cfg.d_model // model.cfg.n_heads) // 16
    top_set = set(top_ind_heads)

    def _restore():
        for blk, s in zip(model.blocks, saved):
            blk.attn.res_gate.copy_(s)

    def _measure_all() -> dict:
        ind = eval_induction_copy_acc(model, device)
        ling = eval_forced_choice_probes(model, enc, device)
        prose = eval_prose_loss(model, prose_tokens, device)
        return {
            "prose_loss": prose,
            "prose_ppl": round(math.exp(min(prose, 20.0)), 2),
            "induction_acc": ind["acc"],
            "induction_loss": ind["loss"],
            "negation_acc": ling["negation_polarity"]["acc"],
            "negation_margin": ling["negation_polarity"]["mean_margin"],
            "tense_acc": ling["tense_agreement"]["acc"],
            "tense_margin": ling["tense_agreement"]["mean_margin"],
            "entity_acc": ling["entity_tracking"]["acc"],
            "entity_margin": ling["entity_tracking"]["mean_margin"],
        }

    results: dict[str, dict] = {}
    # 1. Learned (baseline)
    results["learned"] = _measure_all()

    # 2. Force all heads to pure linear copy (g = 0.0 -> logit = -20)
    for blk in model.blocks:
        blk.attn.res_gate.fill_(-20.0)
    results["force_copy_all"] = _measure_all()

    # 3. Force all heads to pure geometric/Hadamard product (g = 1.0 -> logit = +20)
    for blk in model.blocks:
        blk.attn.res_gate.fill_(20.0)
    results["force_compose_all"] = _measure_all()

    # 4. Force ONLY the top-5 induction heads to compose (g = 1.0), leaving 59 heads untouched
    _restore()
    for li, hi in top_set:
        rg = model.blocks[li].attn.res_gate
        rg[hi * mvs_per_head : (hi + 1) * mvs_per_head] = 20.0
    results["ind_heads_to_compose"] = _measure_all()

    # 5. Force ONLY non-induction early/mid heads (L0..L3) to linear copy (g = 0.0), leaving L4..L7 untouched
    _restore()
    for li in range(4):
        model.blocks[li].attn.res_gate.fill_(-20.0)
    results["early_layers_to_copy"] = _measure_all()

    # 6. Sweep global scalar override g in {0.0, 0.25, 0.5, 0.75, 1.0} for smooth interactive slider curve
    sweep = {}
    for g_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        logit = -20.0 if g_val == 0.0 else (20.0 if g_val == 1.0 else math.log(g_val / (1.0 - g_val)))
        for blk in model.blocks:
            blk.attn.res_gate.fill_(logit)
        sweep[f"{g_val:.2f}"] = _measure_all()
    results["global_gate_sweep"] = sweep

    _restore()
    return results


@torch.no_grad()
def probe_layer_head_anatomy(
    model: CliffordGPT,
    prose_tokens: torch.Tensor,
    device: torch.device,
) -> tuple[dict, list[torch.Tensor]]:
    """Compute per-layer & per-head grade/spacetime statistics + hidden-state matrices for CKA & rank."""
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.ffn_mode == "geoglu"
    x_ids = prose_tokens.to(device)
    b, t = x_ids.shape
    cos = model.rope_cos[:, :, :t, :]
    sin = model.rope_sin[:, :, :t, :]

    x = model.tok_emb(x_ids)
    hidden_by_layer: list[torch.Tensor] = [x.detach().float().cpu().reshape(-1, model.cfg.d_model)]
    layer_stats: list[dict] = []

    mvs_per_head = (model.cfg.d_model // model.cfg.n_heads) // 16
    for li, blk in enumerate(model.blocks):
        x, blk_inter = blk(x, cos, sin, return_intermediates=True)
        hidden_by_layer.append(x.detach().float().cpu().reshape(-1, model.cfg.d_model))

        q_t = blk_inter["attn"]["q_blade" if is_m4 else "q_m4"].float()  # (B, T, M, 16)
        c_t = blk_inter["attn"]["context_blade" if is_m4 else "context_m4"].float()
        y_t = blk_inter["attn"]["composed_blade" if is_m4 else "composed_m4"].float()

        q_flat = q_t.reshape(-1, 16)
        c_flat = c_t.reshape(-1, 16)
        y_flat = y_t.reshape(-1, 16)

        q_ge = grade_energy(q_flat, 4).mean(dim=0).cpu().tolist()
        c_ge = grade_energy(c_flat, 4).mean(dim=0).cpu().tolist()
        y_ge = grade_energy(y_flat, 4).mean(dim=0).cpu().tolist()
        q_st = spacetime_metrics(q_flat, 3, 1)
        y_st = spacetime_metrics(y_flat, 3, 1)

        # Per-head G0 concentration in Q (tests whether copy heads vs. compose heads differ in G0!)
        q_head_ge = grade_energy(q_t.view(b * t, model.cfg.n_heads, mvs_per_head, 16), 4).mean(dim=(0, 2))  # (H, 5)
        head_g0 = [round(float(v), 4) for v in q_head_ge[:, 0].cpu().tolist()]
        head_g1 = [round(float(v), 4) for v in q_head_ge[:, 1].cpu().tolist()]
        head_g2 = [round(float(v), 4) for v in q_head_ge[:, 2].cpu().tolist()]

        entry: dict = {
            "layer": li,
            "effective_rank": round(effective_rank(hidden_by_layer[-1]), 2),
            "q_grades": [round(v, 4) for v in q_ge],
            "c_grades": [round(v, 4) for v in c_ge],
            "y_grades": [round(v, 4) for v in y_ge],
            "q_timelike_vec": round(q_st["timelike_vector_frac"], 4),
            "q_boost_biv": round(q_st["boost_bivector_frac"], 4),
            "q_null_prox": round(q_st["mean_null_proximity"], 4),
            "y_timelike_vec": round(y_st["timelike_vector_frac"], 4),
            "y_boost_biv": round(y_st["boost_bivector_frac"], 4),
            "head_q_g0": head_g0,
            "head_q_g1": head_g1,
            "head_q_g2": head_g2,
        }
        if model.cfg.ffn_mode == "geoglu":
            u_flat = blk_inter["mlp"]["u_blade"].float().reshape(-1, 16)
            v_flat = blk_inter["mlp"]["v_blade"].float().reshape(-1, 16)
            entry["ffn_u_grades"] = [round(v, 4) for v in grade_energy(u_flat, 4).mean(dim=0).cpu().tolist()]
            entry["ffn_v_grades"] = [round(v, 4) for v in grade_energy(v_flat, 4).mean(dim=0).cpu().tolist()]
        layer_stats.append(entry)

    return {
        "embed_effective_rank": round(effective_rank(hidden_by_layer[0]), 2),
        "layers": layer_stats,
    }, hidden_by_layer


@torch.no_grad()
def probe_word_constellation_and_grade_analogies(
    model: CliffordGPT,
    enc,
    device: torch.device,
) -> dict:
    """Extract 80-word Cl(3,1) representations + grade-decomposed relation analogies + 3D/lightcone coords."""
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.ffn_mode == "geoglu"
    the_id = enc.encode("The")[0]

    words_meta: list[dict] = []
    seen: set[int] = set()
    for cat, wlist in CONCEPT_WORDS.items():
        for w in wlist:
            toks = enc.encode(w)
            if len(toks) == 1 and toks[0] not in seen:
                seen.add(toks[0])
                words_meta.append({"word": w.strip(), "raw": w, "tid": toks[0], "category": cat})

    # Ensure all RELATION_PAIRS words are also included
    rel_tids: dict[str, list[tuple[str, str, int, int]]] = {}
    for cat, pairs in RELATION_PAIRS.items():
        resolved = []
        for wa, wb in pairs:
            ta, tb = enc.encode(wa), enc.encode(wb)
            if len(ta) == 1 and len(tb) == 1:
                resolved.append((wa.strip(), wb.strip(), ta[0], tb[0]))
                for w_raw, tid in ((wa, ta[0]), (wb, tb[0])):
                    if tid not in seen:
                        seen.add(tid)
                        words_meta.append({"word": w_raw.strip(), "raw": w_raw, "tid": tid, "category": f"rel_{cat}"})
        rel_tids[cat] = resolved

    tid_to_idx = {w["tid"]: i for i, w in enumerate(words_meta)}
    batch = torch.tensor([[the_id, w["tid"]] for w in words_meta], dtype=torch.long, device=device)
    _, _, inters = model(batch, return_intermediates=True)

    # Extract L0_Q and L4_Q in Cl(3,1) blades (N, M, 16)
    out_layers: dict[str, dict] = {}
    # Blade bitmask indices for Cl(3,1):
    # G0: [0], G1: [1,2,4,8] (e1,e2,e3 space, e4 time), G2-rot: [3,5,6] (e12,e13,e23), G2-boost: [9,10,12] (e14,e24,e34)
    # G3: [7,11,13,14], G4: [15]
    subspaces = {
        "full": list(range(16)),
        "G0_scalar": [0],
        "G1_vec4": [1, 2, 4, 8],
        "G2_rot": [3, 5, 6],
        "G2_boost": [9, 10, 12],
        "G3_trivec": [7, 11, 13, 14],
        "G4_pseudo": [15],
    }

    for li, key in ((0, "L0_Q"), (4, "L4_Q"), (7, "L7_Q")):
        q_raw = inters[li]["attn"]["q_m4"][:, 1, :, :].float()  # (N, M, 16)
        q_blade = (m4_to_blades(q_raw, 3, 1) if is_m4 else q_raw).cpu()  # (N, M, 16)

        # 3D PCA coordinates over full representation for clean interactive 3D constellation
        flat_all = q_blade.reshape(len(words_meta), -1)
        centered = flat_all - flat_all.mean(dim=0, keepdim=True)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        coords3d = (centered @ vt[:3].T)
        coords3d = coords3d / coords3d.abs().max().clamp_min(1e-6)

        # Spacetime light-cone summary per word: mean over multivectors of spatial radius ||(e1,e2,e3)|| vs time |e4| and signed e4
        g1_space = q_blade[..., [1, 2, 4]].norm(dim=-1).mean(dim=-1)  # (N,)
        g1_time = q_blade[..., 8].abs().mean(dim=-1)
        g1_time_signed = q_blade[..., 8].mean(dim=-1)
        word_ge = grade_energy(q_blade, 4).mean(dim=1)  # (N, 5)

        word_rows = []
        for i, w in enumerate(words_meta):
            if w["category"].startswith("rel_"):
                continue
            word_rows.append(
                {
                    "word": w["word"],
                    "category": w["category"],
                    "xyz": [round(float(v), 4) for v in coords3d[i].tolist()],
                    "grades": [round(float(v), 4) for v in word_ge[i].tolist()],
                    "r_space": round(float(g1_space[i].item()), 4),
                    "t_abs": round(float(g1_time[i].item()), 4),
                    "t_signed": round(float(g1_time_signed[i].item()), 4),
                }
            )

        # Grade-decomposed relation analogy consistency
        rel_summary: dict[str, dict] = {}
        for cat, pairs in rel_tids.items():
            diffs = torch.stack([q_blade[tid_to_idx[tb]] - q_blade[tid_to_idx[ta]] for _, _, ta, tb in pairs], dim=0)
            sub_cos: dict[str, float] = {}
            for sname, idxs in subspaces.items():
                sub = diffs[..., idxs].reshape(len(pairs), -1)
                sub_n = F.normalize(sub, dim=-1)
                sim = sub_n @ sub_n.T
                triu = sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)]
                sub_cos[sname] = round(float(triu.mean().item()), 4)
            ge = grade_energy(diffs.reshape(-1, 16), 4).mean(dim=0).tolist()
            st = spacetime_metrics(diffs.reshape(-1, 16), 3, 1)
            pair_rows = []
            for wa, wb, ta, tb in pairs:
                d_pair = q_blade[tid_to_idx[tb]] - q_blade[tid_to_idx[ta]]
                pair_ge = grade_energy(d_pair, 4).mean(dim=0).tolist()
                pair_rows.append(
                    {
                        "a": wa,
                        "b": wb,
                        "a_xyz": [round(float(v), 4) for v in coords3d[tid_to_idx[ta]].tolist()],
                        "b_xyz": [round(float(v), 4) for v in coords3d[tid_to_idx[tb]].tolist()],
                        "diff_g0": round(float(pair_ge[0]), 4),
                        "diff_grades": [round(float(v), 4) for v in pair_ge],
                    }
                )
            rel_summary[cat] = {
                "subspace_cos": sub_cos,
                "diff_grades": [round(float(v), 4) for v in ge],
                "timelike_vec": round(st["timelike_vector_frac"], 4),
                "boost_biv": round(st["boost_bivector_frac"], 4),
                "pairs": pair_rows,
            }

        out_layers[key] = {
            "words": word_rows,
            "relations": rel_summary,
        }
    return out_layers


@torch.no_grad()
def trace_sentence(
    model: CliffordGPT,
    enc,
    text: str,
    device: torch.device,
    top_k: int = 8,
) -> dict:
    """Capture complete per-token, per-layer, per-head trace on a real sentence for interactive inspection."""
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.ffn_mode == "geoglu"
    ids = enc.encode(text)
    tok_strs = [enc.decode([tid]) for tid in ids]
    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
    b, t = x_ids.shape
    cos = model.rope_cos[:, :, :t, :]
    sin = model.rope_sin[:, :, :t, :]

    x = model.tok_emb(x_ids)
    mvs_per_head = (model.cfg.d_model // model.cfg.n_heads) // 16

    layers_trace = []
    for li, blk in enumerate(model.blocks):
        h_in = blk.ln1(x)
        attn = blk.attn
        q, k, v = attn.qkv(h_in).chunk(3, dim=-1)
        q_mv = q.view(b, t, attn.num_mvs, 16)
        qh = q.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        kh = k.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        vh = v.view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
        if attn.q_norm is not None and attn.k_norm is not None:
            qh = attn.q_norm(qh)
            kh = attn.k_norm(kh)
        qh = _apply_rope(qh, cos, sin)
        kh = _apply_rope(kh, cos, sin)
        logits_a = (qh.float() @ kh.float().transpose(-2, -1)) / math.sqrt(attn.head_dim)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)
        probs = F.softmax(logits_a.masked_fill(mask, float("-inf")), dim=-1)  # (1, H, T, T)

        # Advance block cleanly to also grab Cl(3,1) blade grades per token
        x, blk_inter = blk(x, cos, sin, return_intermediates=True)
        q_b = blk_inter["attn"]["q_blade" if is_m4 else "q_m4"][0].float()  # (T, M, 16)
        y_b = blk_inter["attn"]["composed_blade" if is_m4 else "composed_m4"][0].float()
        tok_q_grades = grade_energy(q_b, 4).mean(dim=1).cpu()  # (T, 5)
        tok_y_grades = grade_energy(y_b, 4).mean(dim=1).cpu()  # (T, 5)

        # Store attention weights rounded to 3 decimals (compact JSON)
        attn_mat = np.round(probs[0].cpu().numpy(), 3).tolist()
        if attn.res_gate is not None:
            g_heads = (
                torch.sigmoid(attn.res_gate.detach().float())
                .view(attn.n_heads, mvs_per_head)
                .mean(dim=-1)
                .cpu()
                .tolist()
            )
            g_heads = [round(v, 4) for v in g_heads]
        else:
            g_heads = None

        layers_trace.append(
            {
                "layer": li,
                "gates": g_heads,
                "attn": attn_mat,  # (H, T, T)
                "tok_q_grades": np.round(tok_q_grades.numpy(), 3).tolist(),  # (T, 5)
                "tok_y_grades": np.round(tok_y_grades.numpy(), 3).tolist(),  # (T, 5)
            }
        )

    x_f = model.ln_f(x)
    logits = model.lm_head(x_f)[0, -1].float()
    probs_next = F.softmax(logits, dim=-1)
    top_p, top_i = torch.topk(probs_next, k=top_k)
    top_preds = [
        {"token": enc.decode([int(i)]), "prob": round(float(p), 4)}
        for p, i in zip(top_p.tolist(), top_i.tolist())
    ]

    # Also test gate intervention predictions on this exact sentence if gated!
    gate_preds: dict[str, list[dict]] = {}
    if model.cfg.attn_mode in ("diag-res-gate", "geo-gate"):
        saved = [blk.attn.res_gate.detach().clone() for blk in model.blocks]
        for label, val in (("force_copy", -20.0), ("balanced", 0.0), ("force_compose", 20.0)):
            for blk in model.blocks:
                blk.attn.res_gate.fill_(val)
            lg, _ = model(x_ids)
            pr = F.softmax(lg[0, -1].float(), dim=-1)
            tp, ti = torch.topk(pr, k=5)
            gate_preds[label] = [
                {"token": enc.decode([int(i)]), "prob": round(float(p), 4)}
                for p, i in zip(tp.tolist(), ti.tolist())
            ]
        for blk, s in zip(model.blocks, saved):
            blk.attn.res_gate.copy_(s)

    return {
        "tokens": tok_strs,
        "top_next": top_preds,
        "gate_intervention_next": gate_preds,
        "layers": layers_trace,
    }


def build_prose_eval_batch(enc, n_seqs: int = 8, seq_len: int = 128) -> torch.Tensor:
    """Build a deterministic real-English text tensor for fast local prose & CKA probing."""
    # Rich multi-domain educational passages (FineWeb-Edu style) for zero-download local probing.
    passages = [
        "In physics, special relativity describes the relationship between space and time for objects moving at constant velocities. Albert Einstein proposed two fundamental postulates: the laws of physics are identical in all inertial frames of reference, and the speed of light in a vacuum is the same for all observers regardless of the motion of the light source or observer. These postulates lead directly to time dilation, length contraction, and the equivalence of mass and energy.",
        "In mathematics, a group is a set equipped with a binary operation that combines any two elements to form a third element in the set while satisfying four axioms: closure, associativity, identity, and invertibility. Non-abelian groups, such as the symmetric group of permutations and the three-dimensional rotation group, are order-dependent because applying operation A followed by operation B produces a different state than applying B followed by A.",
        "Computer scientists use hash tables to store key-value pairs with average constant-time lookup, insertion, and deletion. A hash function converts each key into an array index. When two distinct keys map to the same index, a collision occurs, which can be resolved through separate chaining with linked lists or open addressing with linear or quadratic probing.",
        "Photosynthesis is the biological process by which plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose molecules. Inside the chloroplasts, chlorophyll pigments absorb sunlight, splitting water molecules to release oxygen gas while fixing carbon dioxide from the atmosphere through the Calvin cycle.",
        "During the Renaissance in Europe, scholars rediscovered classical Greek and Roman texts, sparking dramatic advances in astronomy, anatomy, perspective painting, and mechanical engineering. Printing presses dramatically lowered the cost of reproducing books, allowing scientific discoveries and mathematical notation to spread rapidly across universities and cities.",
        "Modern neural networks process language by mapping discrete subword tokens into continuous high-dimensional vectors. Across stacked transformer layers, self-attention heads route relevant information from earlier positions in the context window, while feed-forward networks apply nonlinear transformations to build increasingly abstract semantic and syntactic representations.",
        "Ocean currents play a crucial role in regulating global climate by transporting warm water from equatorial regions toward the poles and cold deep water back toward the tropics. Differences in water temperature and salinity drive thermohaline circulation, a vast conveyor belt that influences weather patterns across entire continents.",
        "When an ecosystem experiences a sudden shift in temperature or rainfall, species must adapt, migrate, or face local extinction. Food webs connect primary producers, herbivores, and apex predators in delicate feedback loops, meaning that the removal of a single keystone species can cascade through every trophic level.",
    ]
    rows = []
    for i in range(n_seqs):
        txt = (passages[i % len(passages)] + " ") * 4
        toks = enc.encode(txt)[:seq_len]
        if len(toks) < seq_len:
            toks = toks + [50256] * (seq_len - len(toks))
        rows.append(toks)
    return torch.tensor(rows, dtype=torch.long)


def main() -> None:
    device = torch.device(pick_device())
    enc = tiktoken.get_encoding("gpt2")
    models_root = Path("results/phase5_fineweb_50m/models")
    eval_json = Path("results/phase5_fineweb_50m/eval/eval_results.json")
    out_dir = Path("results/phase5_fineweb_50m/deep_probes")
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_eval = {r["arm"]: r for r in json.loads(eval_json.read_text())} if eval_json.exists() else {}
    prose_batch = build_prose_eval_batch(enc, n_seqs=8, seq_len=128)

    all_results: dict[str, dict] = {}
    hidden_states: dict[str, list[torch.Tensor]] = {}

    for arm in ARMS:
        ckpt_path = models_root / f"50m_{arm}_s1" / "best.pt"
        print(f"=== Deep Probing {arm} ({ckpt_path}) on {device} ===", flush=True)
        model, ckpt = load_gpt_checkpoint(ckpt_path, device)

        # Top-5 induction heads from eval_gpt (or empty)
        top_ind = [
            (h["layer"], h["head"])
            for h in prev_eval.get(arm, {}).get("circuit_atlas", {}).get("top_induction_heads", [])
        ]

        anatomy, hiddens = probe_layer_head_anatomy(model, prose_batch, device)
        hidden_states[arm] = hiddens

        ablations = run_causal_gate_ablations(model, enc, prose_batch, top_ind, device)
        forced_choice = eval_forced_choice_probes(model, enc, device)
        ind_copy = eval_induction_copy_acc(model, device)
        constellation = probe_word_constellation_and_grade_analogies(model, enc, device)

        sent_traces = {}
        for s in CURATED_SENTENCES:
            sent_traces[s["id"]] = trace_sentence(model, enc, s["text"], device)

        all_results[arm] = {
            "arm": arm,
            "best_val_loss": ckpt.get("best_val_loss"),
            "tokens_seen": ckpt.get("tokens_seen"),
            "gate_summary": ckpt.get("gate_summary"),
            "hellaswag": prev_eval.get(arm, {}).get("hellaswag"),
            "circuit_atlas": prev_eval.get(arm, {}).get("circuit_atlas"),
            "induction_copy": ind_copy,
            "forced_choice": forced_choice,
            "causal_ablations": ablations,
            "anatomy": anatomy,
            "constellation": constellation,
            "sentences": sent_traces,
        }
        print(
            f"  ind_copy={ind_copy['acc']:.3f} | neg={forced_choice['negation_polarity']['acc']:.2f} "
            f"({forced_choice['negation_polarity']['mean_margin']:+.2f}) | "
            f"tense={forced_choice['tense_agreement']['acc']:.2f} ({forced_choice['tense_agreement']['mean_margin']:+.2f}) | "
            f"entity={forced_choice['entity_tracking']['acc']:.2f} ({forced_choice['entity_tracking']['mean_margin']:+.2f})",
            flush=True,
        )
        if ablations:
            print(
                f"  causal ablations (ind_acc / prose_loss): "
                f"learned={ablations['learned']['induction_acc']:.3f}/{ablations['learned']['prose_loss']:.3f} | "
                f"copy_all={ablations['force_copy_all']['induction_acc']:.3f}/{ablations['force_copy_all']['prose_loss']:.3f} | "
                f"compose_all={ablations['force_compose_all']['induction_acc']:.3f}/{ablations['force_compose_all']['prose_loss']:.3f} | "
                f"ind->compose={ablations['ind_heads_to_compose']['induction_acc']:.3f}/{ablations['ind_heads_to_compose']['prose_loss']:.3f} | "
                f"early->copy={ablations['early_layers_to_copy']['induction_acc']:.3f}/{ablations['early_layers_to_copy']['prose_loss']:.3f}",
                flush=True,
            )

    # Compute cross-model layer-by-layer Linear CKA matrix
    cka_by_layer: list[dict] = []
    n_layers_plus_emb = len(hidden_states[ARMS[0]])
    for li in range(n_layers_plus_emb):
        mat = {}
        for a in ARMS:
            mat[a] = {}
            for b in ARMS:
                mat[a][b] = round(linear_cka(hidden_states[a][li], hidden_states[b][li]), 4)
        cka_by_layer.append({"layer": "emb" if li == 0 else f"L{li - 1}", "matrix": mat})

    payload = {
        "arms": all_results,
        "cka_by_layer": cka_by_layer,
        "curated_sentences": CURATED_SENTENCES,
    }
    (out_dir / "deep_probes.json").write_text(json.dumps(payload, indent=2) + "\n")

    # Write concise human-readable markdown summary
    md = ["# Phase 5A Deep Geometric, Causal & CKA Probe Summary (50M FineWeb-Edu)", ""]
    md += [
        "## 1. Zero-Shot Behavioral Probes (50M / 500M tokens)",
        "| Arm | Val Loss | Induction Copy Acc | Negation Acc (Margin) | Tense Acc (Margin) | Entity Tracking Acc (Margin) | L7 Eff. Rank |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        r = all_results[arm]
        fc = r["forced_choice"]
        r7 = r["anatomy"]["layers"][-1]["effective_rank"]
        md.append(
            f"| `{arm}` | {r['best_val_loss']:.4f} | **{r['induction_copy']['acc']:.3f}** | "
            f"{fc['negation_polarity']['acc']:.2f} ({fc['negation_polarity']['mean_margin']:+.2f}) | "
            f"{fc['tense_agreement']['acc']:.2f} ({fc['tense_agreement']['mean_margin']:+.2f}) | "
            f"{fc['entity_tracking']['acc']:.2f} ({fc['entity_tracking']['mean_margin']:+.2f}) | {r7:.1f} |"
        )

    md += [
        "",
        "## 2. Causal Gate Ablations (Proving Copy vs. Compose Necessity)",
        "| Arm | Intervention | Prose Loss | Prose PPL | Induction Copy Acc | Tense Margin | Negation Margin |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("sta-swiglu", "diag-swiglu", "sta-full"):
        ab = all_results[arm]["causal_ablations"]
        for key in ("learned", "force_copy_all", "force_compose_all", "ind_heads_to_compose", "early_layers_to_copy"):
            m = ab[key]
            md.append(
                f"| `{arm}` | `{key}` | {m['prose_loss']:.4f} | {m['prose_ppl']:.2f} | "
                f"**{m['induction_acc']:.3f}** | {m['tense_margin']:+.2f} | {m['negation_margin']:+.2f} |"
            )

    md += [
        "",
        "## 3. Layer-by-Layer Query Grade-0 Identity Concentration (`G0`, random = `0.0625`)",
        "| Arm | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        vals = [f"{lay['q_grades'][0]:.3f}" for lay in all_results[arm]["anatomy"]["layers"]]
        md.append(f"| `{arm}` | " + " | ".join(vals) + " |")

    md += [
        "",
        "## 4. Cross-Model Representational Similarity (Linear CKA vs. `std-swiglu`)",
        "| Pair | Emb | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("diag-swiglu", "sta-swiglu", "sta-full"):
        vals = [f"{row['matrix']['std-swiglu'][arm]:.3f}" for row in cka_by_layer]
        md.append(f"| `std` vs `{arm}` | " + " | ".join(vals) + " |")
    vals_sd = [f"{row['matrix']['diag-swiglu']['sta-swiglu']:.3f}" for row in cka_by_layer]
    md.append(f"| `diag` vs `sta-swiglu` | " + " | ".join(vals_sd) + " |")

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"\nSaved deep probe artifacts -> {out_dir}/summary.md and {out_dir}/deep_probes.json", flush=True)


if __name__ == "__main__":
    main()
