"""Compile Phase 5A (FineWeb-Edu 50M) + Phase 5B/5C (Code+Math+Prose 50M) telemetry into explorer/data.js."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEEP_PROBES = ROOT / "results" / "phase5_fineweb_50m" / "deep_probes" / "deep_probes.json"
RUNS_JSONL = ROOT / "results" / "phase5_fineweb_50m" / "runs.jsonl"
CM_PROBES = ROOT / "results" / "phase5b_codemath_50m" / "probes" / "codemath_probes.json"
CM_RUNS = ROOT / "results" / "phase5b_codemath_50m" / "runs.jsonl"
CM_TOK_CKPT = ROOT / "results" / "phase5b_codemath_50m" / "models" / "50m_sta-tok-swiglu_s1" / "best.pt"
OUT_JS = ROOT / "explorer" / "data.js"


def extract_token_gate_strips() -> dict[str, dict]:
    """Run sta-tok-swiglu locally on the 3 Code/Math/Prose snippets to export per-token g_h(x_t)."""
    if not CM_TOK_CKPT.exists():
        return {}
    import tiktoken
    import torch

    from gdnn.algebra import pick_device
    from gdnn.experiments.eval_gpt import load_gpt_checkpoint
    from gdnn.experiments.probe_codemath_50m import DOMAIN_SNIPPETS

    device = torch.device(pick_device())
    enc = tiktoken.get_encoding("gpt2")
    model, _ = load_gpt_checkpoint(CM_TOK_CKPT, device)
    strips: dict[str, dict] = {}
    with torch.no_grad():
        for dom, text in DOMAIN_SNIPPETS.items():
            ids = enc.encode(text)
            toks = [enc.decode([i]) for i in ids]
            x = torch.tensor([ids], dtype=torch.long, device=device)
            _, _, inters = model(x, return_intermediates=True)
            layer_g = [inter["attn"]["gate"][0].float().mean(dim=-1).cpu().tolist() for inter in inters]
            # Mean across late layers L4..L7 plus L4 specifically
            l4_7 = [round(sum(layer_g[l][t] for l in range(4, 8)) / 4.0, 4) for t in range(len(toks))]
            l4 = [round(layer_g[4][t], 4) for t in range(len(toks))]
            strips[dom] = {
                "tokens": toks,
                "g_l4_7": l4_7,
                "g_l4": l4,
            }
    return strips


def main() -> None:
    if not DEEP_PROBES.exists():
        raise SystemExit(f"Missing {DEEP_PROBES}. Run `uv run python -m gdnn.experiments.deep_probe_50m` first.")

    probes = json.loads(DEEP_PROBES.read_text())
    runs_by_arm: dict[str, dict] = {}
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            runs_by_arm[row["arm"]] = {
                "params_total": row["params_total"],
                "params_non_emb": row["params_non_emb"],
                "best_val_loss": row["best_val_loss"],
                "best_val_ppl": row["best_val_ppl"],
                "tok_per_s": row["tok_per_s"],
                "wall_s": row["wall_s"],
                "curve": row.get("curve", {}),
            }

    for arm, info in probes["arms"].items():
        if arm in runs_by_arm:
            info["training"] = runs_by_arm[arm]
        for sid, sdata in info.get("sentences", {}).items():
            for lay in sdata.get("layers", []):
                dense = lay.pop("attn", None)
                if dense is None:
                    continue
                sparse_heads = []
                for hmat in dense:
                    tok_links = []
                    for row in hmat:
                        pairs = [[j, round(w, 3)] for j, w in enumerate(row) if w >= 0.025]
                        pairs.sort(key=lambda p: p[1], reverse=True)
                        tok_links.append(pairs[:8])
                    sparse_heads.append(tok_links)
                lay["attn_sparse"] = sparse_heads

    # Attach Phase 5B/5C Code+Math+Prose 7-arm results & per-token gate strips
    if CM_PROBES.exists():
        cm_data = json.loads(CM_PROBES.read_text())
        cm_runs = {}
        if CM_RUNS.exists():
            for line in CM_RUNS.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    cm_runs[r["arm"]] = r
        probes["codemath"] = {
            "arms": cm_data,
            "runs": cm_runs,
            "tok_gate_strips": extract_token_gate_strips(),
        }

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(probes, separators=(",", ":"))
    OUT_JS.write_text(f"window.EXPLORER_DATA = {raw};\n")
    size_kb = OUT_JS.stat().st_size / 1024.0
    print(f"Wrote {OUT_JS} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
