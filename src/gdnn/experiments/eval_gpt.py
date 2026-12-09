"""Evaluation & Spacetime Algebra Cl(3, 1) Circuit Inspection Suite for CliffordGPT checkpoints.

Runs locally on Apple M4 Max (MPS/CPU) or CUDA on compact ``best.pt`` checkpoints from
``fineweb_gpt.py`` and produces a unified markdown + JSON report covering:

1. **Zero-shot LM benchmarks (GPT-2 / llm.c compatible):**
   - FineWeb-Edu validation loss & perplexity (optional if shard present)
   - HellaSwag validation ``acc_norm`` & ``acc`` (downloads Karpathy's ``hellaswag_val.jsonl``)
2. **Layer x Head Functional Circuit Atlas:**
   - Correlates each attention head's learned Clifford gate ``g_h`` with its
     **induction-head score**, **previous-token score**, and live ``[Q, C]`` commutator ratio.
3. **Real-World Spacetime Embedding & Relation Geometry:**
   - Losslessly maps native ``M_4(R)`` representations back to exact ``Cl(3, 1)`` blades
     via ``m4_to_blades`` and measures grade energies, Minkowski light-cone character,
     boost-vs-rotation bivector split, and analogy consistency across 6 semantic relation
     categories (temporal/causal, tense, polarity, spatial, gender, comparative).

Example:
    uv run python -m gdnn.experiments.eval_gpt \\
        --checkpoints results/phase5_fineweb_50m/models/*/best.pt \\
        --out-dir results/phase5_fineweb_50m/eval \\
        --hellaswag-limit 1000
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..algebra import pick_device
from ..gpt import CliffordGPT, GPTConfig, _apply_rope
from ..m4_fused import m4_to_blades
from ..probes import grade_energy, spacetime_metrics

HELLASWAG_HF_API = (
    "https://datasets-server.huggingface.co/rows?dataset=Rowan/hellaswag&config=default&split=validation"
)

# Clean single-token GPT-2 BPE word pairs (leading space matches natural in-sentence BPE tokens).
RELATION_PAIRS: dict[str, list[tuple[str, str]]] = {
    "temporal_causal": [
        (" before", " after"),
        (" start", " end"),
        (" cause", " effect"),
        (" past", " future"),
        (" old", " new"),
        (" question", " answer"),
        (" open", " close"),
        (" early", " late"),
    ],
    "verb_tense": [
        (" walk", " walked"),
        (" run", " ran"),
        (" go", " went"),
        (" make", " made"),
        (" see", " saw"),
        (" take", " took"),
        (" think", " thought"),
        (" write", " wrote"),
    ],
    "polarity_negation": [
        (" good", " bad"),
        (" true", " false"),
        (" happy", " sad"),
        (" safe", " dangerous"),
        (" always", " never"),
        (" love", " hate"),
        (" win", " lose"),
        (" right", " wrong"),
    ],
    "spatial": [
        (" up", " down"),
        (" left", " right"),
        (" in", " out"),
        (" inside", " outside"),
        (" above", " below"),
        (" near", " far"),
        (" north", " south"),
        (" east", " west"),
    ],
    "gender_kinship": [
        (" king", " queen"),
        (" man", " woman"),
        (" boy", " girl"),
        (" he", " she"),
        (" father", " mother"),
        (" brother", " sister"),
        (" son", " daughter"),
        (" prince", " princess"),
    ],
    "comparative_scale": [
        (" big", " small"),
        (" hot", " cold"),
        (" fast", " slow"),
        (" high", " low"),
        (" long", " short"),
        (" strong", " weak"),
        (" rich", " poor"),
        (" light", " dark"),
    ],
}


def load_gpt_checkpoint(path: Path, device: torch.device) -> tuple[CliffordGPT, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["cfg"])
    model = CliffordGPT(cfg)
    state = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state)
    model.to(device).eval()
    return model, ckpt


def get_gpt2_encoder():
    try:
        import tiktoken
    except ImportError as exc:
        raise SystemExit(
            "tiktoken is required for HellaSwag and BPE word-relation probes. "
            "Install with: uv pip install tiktoken"
        ) from exc
    return tiktoken.get_encoding("gpt2")


def ensure_hellaswag(cache_dir: Path, need_rows: int = 2000) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "hellaswag_val.jsonl"
    existing = 0
    if dest.exists():
        with dest.open() as f:
            existing = sum(1 for _ in f)
    if existing >= need_rows:
        return dest
    print(f"Downloading HellaSwag validation rows ({existing} -> {need_rows}) via HuggingFace API -> {dest}", flush=True)
    mode = "a" if existing > 0 else "w"
    with dest.open(mode) as f:
        offset = existing
        while offset < need_rows:
            batch = min(100, need_rows - offset)
            url = f"{HELLASWAG_HF_API}&offset={offset}&length={batch}"
            req = urllib.request.Request(url, headers={"User-Agent": "geometric-dnn/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rows = payload.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item["row"]
                f.write(
                    json.dumps(
                        {
                            "ctx": row["ctx"],
                            "endings": row["endings"],
                            "label": int(row["label"]),
                        }
                    )
                    + "\n"
                )
            offset += len(rows)
    return dest


@torch.no_grad()
def eval_hellaswag(
    model: CliffordGPT,
    enc,
    hellaswag_path: Path,
    device: torch.device,
    limit: int | None = None,
) -> dict[str, float]:
    """Exact llm.c / lm-eval HellaSwag zero-shot evaluation (acc & length-normalized acc_norm)."""
    rows = []
    with hellaswag_path.open() as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))

    autocast_dtype = torch.bfloat16 if device.type in ("cuda", "mps") else None
    n_total = 0
    n_correct = 0
    n_correct_norm = 0

    for ex in rows:
        ctx_tokens = enc.encode(ex["ctx"])
        label = int(ex["label"])
        endings = ex["endings"]

        tok_rows = []
        mask_rows = []
        max_len = 0
        for end in endings:
            end_tokens = enc.encode(" " + end)
            seq = (ctx_tokens + end_tokens)[-model.cfg.context_len :]
            end_len = min(len(end_tokens), len(seq) - 1)
            mask = [0] * (len(seq) - end_len) + [1] * end_len
            tok_rows.append(seq)
            mask_rows.append(mask)
            max_len = max(max_len, len(seq))

        tokens = torch.zeros((4, max_len), dtype=torch.long, device=device)
        mask = torch.zeros((4, max_len), dtype=torch.float32, device=device)
        for j, (s, m) in enumerate(zip(tok_rows, mask_rows)):
            tokens[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[j, : len(m)] = torch.tensor(m, dtype=torch.float32, device=device)

        if autocast_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                logits, _ = model(tokens)
        else:
            logits, _ = model(tokens)

        shift_logits = logits[:, :-1, :].float().contiguous()
        shift_tokens = tokens[:, 1:].contiguous()
        shift_mask = mask[:, 1:].contiguous()

        losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_tokens.view(-1),
            reduction="none",
        ).view(4, -1)
        masked_losses = losses * shift_mask
        sum_loss = masked_losses.sum(dim=-1)
        avg_loss = sum_loss / shift_mask.sum(dim=-1).clamp_min(1.0)

        pred = int(sum_loss.argmin().item())
        pred_norm = int(avg_loss.argmin().item())
        n_total += 1
        n_correct += int(pred == label)
        n_correct_norm += int(pred_norm == label)

    return {
        "n": n_total,
        "acc": round(n_correct / max(n_total, 1), 4),
        "acc_norm": round(n_correct_norm / max(n_total, 1), 4),
    }


@torch.no_grad()
def probe_head_circuit_atlas(
    model: CliffordGPT,
    device: torch.device,
    n_seqs: int = 32,
    half_len: int = 48,
) -> dict[str, object]:
    """Measure per-head induction score, previous-token score, and correlation with learned g_h.

    Constructs repeated-sequence probes ``[BOS, x_1..x_L, x_1..x_L]`` (standard Olsson et al.
    induction-head diagnostic): an induction head at position ``L + i`` attends sharply to
    ``i + 1`` (the token immediately following the previous occurrence of ``x_i``).
    """
    gen = torch.Generator().manual_seed(2026)
    # Sample from common GPT-2 token range [100, 10000) to avoid special/rare tokens.
    prefix = torch.randint(100, 10000, (n_seqs, half_len), generator=gen)
    bos = torch.full((n_seqs, 1), 50256, dtype=torch.long)
    seqs = torch.cat([bos, prefix, prefix], dim=1).to(device)  # (B, 1 + 2*L)
    b, t = seqs.shape

    cos = model.rope_cos[:, :, :t, :]
    sin = model.rope_sin[:, :, :t, :]
    x = model.tok_emb(seqs)

    # Indices for induction (pos L+1+i -> target 2+i) and prev-token (pos p -> p-1)
    ind_q = torch.arange(half_len + 1, t - 1, device=device)
    ind_k = ind_q - half_len + 1
    prev_q = torch.arange(1, t, device=device)
    prev_k = prev_q - 1

    layers_atlas: list[dict] = []
    all_g: list[float] = []
    all_ind: list[float] = []
    all_prev: list[float] = []
    all_comm: list[float] = []

    mvs_per_head = (model.cfg.d_model // model.cfg.n_heads) // 16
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

        logits = (qh.float() @ kh.float().transpose(-2, -1)) / math.sqrt(attn.head_dim)
        causal_mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)
        logits = logits.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(logits, dim=-1)  # (B, H, T, T)

        # Induction score & previous-token score per head
        ind_scores = probs[:, :, ind_q, ind_k].mean(dim=(0, 2)).cpu().tolist()
        prev_scores = probs[:, :, prev_q, prev_k].mean(dim=(0, 2)).cpu().tolist()

        # Live Cl(3,1) commutator ratio ||Q*C - C*Q|| / (2 ||Q|| ||C||) per head
        ch = (probs.to(vh.dtype) @ vh).transpose(1, 2).contiguous().view(b, t, attn.num_mvs, 16)
        qm = q_mv.float().unflatten(-1, (4, 4))
        cm = ch.float().unflatten(-1, (4, 4))
        comm = (qm @ cm - cm @ qm).flatten(-2).norm(dim=-1)
        denom = (2.0 * q_mv.float().norm(dim=-1) * ch.float().norm(dim=-1)).clamp_min(1e-8)
        comm_per_head = (comm / denom).mean(dim=(0, 1)).view(attn.n_heads, mvs_per_head).mean(dim=-1).cpu().tolist()

        if attn.res_gate is not None:
            if attn.res_gate.ndim == 2 and attn.res_gate.shape[-1] == 3:
                # Hybrid 3-way simplex: track (1 - w_copy) = total multiplicative weight per head
                w = torch.softmax(attn.res_gate.detach().float(), dim=-1)
                g_heads = (1.0 - w[:, 0]).view(attn.n_heads, mvs_per_head).mean(dim=-1).cpu().tolist()
            else:
                g_heads = (
                    torch.sigmoid(attn.res_gate.detach().float())
                    .view(attn.n_heads, mvs_per_head)
                    .mean(dim=-1)
                    .cpu()
                    .tolist()
                )
        elif attn.gate_proj is not None:
            raw_g = attn.gate_proj(h_in).float()
            if attn.mode == "hybrid-tok-gate":
                w = torch.softmax(raw_g.view(b, t, attn.num_mvs, 3), dim=-1)
                g_tok = (1.0 - w[..., 0]).mean(dim=(0, 1))
            else:
                g_tok = torch.sigmoid(raw_g).mean(dim=(0, 1))
            g_heads = g_tok.view(attn.n_heads, mvs_per_head).mean(dim=-1).cpu().tolist()
        else:
            g_heads = None

        layer_entry = {
            "layer": li,
            "induction": [round(v, 4) for v in ind_scores],
            "prev_token": [round(v, 4) for v in prev_scores],
            "commutator": [round(v, 4) for v in comm_per_head],
            "gate": [round(v, 4) for v in g_heads] if g_heads is not None else None,
        }
        layers_atlas.append(layer_entry)
        all_ind.extend(ind_scores)
        all_prev.extend(prev_scores)
        all_comm.extend(comm_per_head)
        if g_heads is not None:
            all_g.extend(g_heads)

        # Advance residual stream accurately to next layer
        x = blk(x, cos, sin)

    def _corr(xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 3 or len(xs) != len(ys):
            return None
        ax = np.asarray(xs, dtype=np.float64)
        ay = np.asarray(ys, dtype=np.float64)
        if ax.std() < 1e-9 or ay.std() < 1e-9:
            return None
        return round(float(np.corrcoef(ax, ay)[0, 1]), 4)

    # Identify top-5 induction heads and report their mean g_h vs. non-induction heads
    top_ind_idx = np.argsort(all_ind)[::-1][:5].tolist()
    top_ind_heads = [
        {
            "layer": i // model.cfg.n_heads,
            "head": i % model.cfg.n_heads,
            "induction": round(all_ind[i], 4),
            "gate": round(all_g[i], 4) if all_g else None,
        }
        for i in top_ind_idx
    ]

    return {
        "mean_induction": round(float(np.mean(all_ind)), 4),
        "max_induction": round(float(np.max(all_ind)), 4),
        "mean_commutator": round(float(np.mean(all_comm)), 4),
        "corr_gate_induction": _corr(all_g, all_ind) if all_g else None,
        "corr_gate_prev_token": _corr(all_g, all_prev) if all_g else None,
        "corr_gate_commutator": _corr(all_g, all_comm) if all_g else None,
        "top_induction_heads": top_ind_heads,
        "layers": layers_atlas,
    }


@torch.no_grad()
def probe_spacetime_relations(
    model: CliffordGPT,
    enc,
    device: torch.device,
) -> dict[str, object]:
    """Probe Cl(3,1) grade & Minkowski light-cone geometry on real English semantic relations.

    Maps token embeddings and Layer-0 / Mid-layer Q & FFN-u projections losslessly from
    native ``M_4(R)`` coordinates back into ``Cl(3, 1)`` blades.
    """
    is_m4 = model.cfg.attn_mode.startswith("geo") or model.cfg.ffn_mode == "geoglu"
    n_layers = model.cfg.n_layers
    probe_layers = sorted({0, n_layers // 2, n_layers - 1})

    # Resolve single-token pairs
    valid_groups: dict[str, list[tuple[str, str, int, int]]] = {}
    all_tids: list[int] = []
    for cat, pairs in RELATION_PAIRS.items():
        resolved = []
        for wa, wb in pairs:
            ta = enc.encode(wa)
            tb = enc.encode(wb)
            if len(ta) == 1 and len(tb) == 1:
                resolved.append((wa.strip(), wb.strip(), ta[0], tb[0]))
                all_tids.extend([ta[0], tb[0]])
        if len(resolved) >= 3:
            valid_groups[cat] = resolved

    unique_tids = sorted(set(all_tids))
    tid_to_idx = {tid: i for i, tid in enumerate(unique_tids)}
    # Feed each word in a neutral minimal context ("The" + word) so contextual Q/u activations are realistic.
    the_id = enc.encode("The")[0]
    ctx_batch = torch.tensor([[the_id, tid] for tid in unique_tids], dtype=torch.long, device=device)

    _, _, inters = model(ctx_batch, return_intermediates=True)

    results: dict[str, dict] = {}
    for li in probe_layers:
        # Take position 1 (the target word) for Q multivectors mapped into Cl(3,1) blades.
        q_raw = inters[li]["attn"]["q_m4"][:, 1, :, :].float()  # (N_words, M, 16)
        q_blade = m4_to_blades(q_raw, 3, 1) if is_m4 else q_raw

        layer_res: dict[str, dict] = {}
        for cat, pairs in valid_groups.items():
            diffs = []
            for _, _, ta, tb in pairs:
                diffs.append(q_blade[tid_to_idx[tb]] - q_blade[tid_to_idx[ta]])  # (M, 16)
            diff_t = torch.stack(diffs, dim=0)  # (P, M, 16)

            # Analogy consistency: mean pairwise cosine across different pairs in the same category
            flat = F.normalize(diff_t.reshape(len(pairs), -1), dim=-1)
            sim = flat @ flat.T
            triu = sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)]
            analogy_cos = float(triu.mean().item())

            # Spacetime & grade geometry of the semantic difference multivectors
            ge = grade_energy(diff_t.reshape(-1, 16), n=4).mean(dim=0).cpu().tolist()
            st = spacetime_metrics(diff_t.reshape(-1, 16), p=3, q=1)
            layer_res[cat] = {
                "pairs": len(pairs),
                "analogy_cos": round(analogy_cos, 4),
                "grades": [round(v, 4) for v in ge],
                "timelike_vec_frac": round(st["timelike_vector_frac"], 4),
                "boost_biv_frac": round(st["boost_bivector_frac"], 4),
                "null_proximity": round(st["mean_null_proximity"], 4),
            }
        results[f"L{li}_Q"] = layer_res
    return results


def write_eval_markdown(out_dir: Path, records: list[dict]) -> Path:
    lines = ["# CliffordGPT Evaluation & Spacetime Circuit Report", ""]

    if any("hellaswag" in r for r in records):
        lines += [
            "## Zero-Shot Benchmark Summary",
            "| Arm (Seed) | Tokens | Best Val Loss | HellaSwag Acc | HellaSwag AccNorm | Max Induction | Corr(g_h, Induction) | Corr(g_h, Commutator) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in records:
            hs = r.get("hellaswag", {})
            at = r.get("circuit_atlas", {})
            lines.append(
                f"| `{r['arm']}` (s{r['seed']}) | {r['tokens_seen'] / 1e6:.0f}M | {r['best_val_loss']:.4f} | "
                f"{hs.get('acc', float('nan')):.4f} | **{hs.get('acc_norm', float('nan')):.4f}** | "
                f"{at.get('max_induction', float('nan')):.4f} | {at.get('corr_gate_induction', '-')} | "
                f"{at.get('corr_gate_commutator', '-')} |"
            )
        lines.append("")

    for r in records:
        rel = r.get("spacetime_relations")
        if not rel:
            continue
        lines.append(f"## Spacetime Relation Geometry: `{r['arm']}` (s{r['seed']})")
        for layer_key, cats in rel.items():
            lines.append(f"### {layer_key}")
            lines.append("| Relation | Analogy Cos | Timelike Vec | Boost Biv | Null Prox | Grades (G0..G4) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
            for cat, m in cats.items():
                g_str = ", ".join(f"{g:.2f}" for g in m["grades"])
                lines.append(
                    f"| `{cat}` | {m['analogy_cos']:.3f} | {m['timelike_vec_frac']:.3f} | "
                    f"{m['boost_biv_frac']:.3f} | {m['null_proximity']:.3f} | `[{g_str}]` |"
                )
        lines.append("")

    md_path = out_dir / "eval_report.md"
    md_path.write_text("\n".join(lines) + "\n")
    return md_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", required=True, help="Paths or globs to best.pt checkpoints")
    p.add_argument("--out-dir", default="results/phase5_eval")
    p.add_argument("--cache-dir", default="data/eval_cache")
    p.add_argument("--hellaswag-limit", type=int, default=1000, help="Examples to eval (0 to skip, -1 for full 10042)")
    p.add_argument("--skip-relations", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    ckpt_paths: list[Path] = []
    for pat in args.checkpoints:
        matches = sorted(glob.glob(pat))
        if matches:
            ckpt_paths.extend(Path(m) for m in matches)
        else:
            ckpt_paths.append(Path(pat))
    if not ckpt_paths:
        raise SystemExit("No checkpoints matched.")

    device = torch.device(args.device or pick_device())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = None
    hs_path = None
    if args.hellaswag_limit != 0 or not args.skip_relations:
        enc = get_gpt2_encoder()
    if args.hellaswag_limit != 0:
        need = 10042 if args.hellaswag_limit < 0 else args.hellaswag_limit
        hs_path = ensure_hellaswag(Path(args.cache_dir), need_rows=need)

    records: list[dict] = []
    for path in ckpt_paths:
        print(f"=== Evaluating {path} on {device} ===", flush=True)
        model, ckpt = load_gpt_checkpoint(path, device)
        rec: dict = {
            "checkpoint": str(path),
            "arm": ckpt.get("arm", path.parent.name),
            "preset": ckpt.get("preset", "unknown"),
            "seed": ckpt.get("seed", 0),
            "tokens_seen": ckpt.get("tokens_seen", 0),
            "best_val_loss": ckpt.get("best_val_loss", float("nan")),
            "gate_summary": ckpt.get("gate_summary"),
        }
        rec["circuit_atlas"] = probe_head_circuit_atlas(model, device)
        print(
            f"  circuit_atlas: max_ind={rec['circuit_atlas']['max_induction']:.3f} "
            f"corr(g,ind)={rec['circuit_atlas']['corr_gate_induction']} "
            f"corr(g,comm)={rec['circuit_atlas']['corr_gate_commutator']}",
            flush=True,
        )
        if hs_path is not None and enc is not None:
            lim = None if args.hellaswag_limit < 0 else args.hellaswag_limit
            rec["hellaswag"] = eval_hellaswag(model, enc, hs_path, device, limit=lim)
            print(
                f"  hellaswag ({rec['hellaswag']['n']}): acc={rec['hellaswag']['acc']:.4f} "
                f"acc_norm={rec['hellaswag']['acc_norm']:.4f}",
                flush=True,
            )
        if not args.skip_relations and enc is not None:
            rec["spacetime_relations"] = probe_spacetime_relations(model, enc, device)
        records.append(rec)

    (out_dir / "eval_results.json").write_text(json.dumps(records, indent=2) + "\n")
    md_path = write_eval_markdown(out_dir, records)
    print(f"Wrote evaluation report -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
