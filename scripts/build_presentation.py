#!/usr/bin/env python3
"""Build data artifacts (presentation/data.js and presentation/data.json) from results/.

Run this script any time new experiment runs finish to refresh the web presentation:

    uv run python scripts/build_presentation.py
    # or with plain stdlib python3:
    python3 scripts/build_presentation.py

It automatically discovers:
  - Experiment 1 directories: results/<exp_name>/ (final.jsonl, stage2.jsonl, tune.jsonl, report.md)
  - Experiment 1b fraction sweeps: results/fraction/<task>/ (final.jsonl, select.jsonl, report.md)
  - New tasks, new model arms (e.g. graded-*, xor-scrambled, twosided-*, dense, lowrank-*), and new fractions.
  - Falls back cleanly to report.md if raw .jsonl files are absent.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "presentation"

TARGET = 0.99
HOLD = 10

# Canonical ordering and algebraic metadata for the 8 finite groups.
# Any newly added task not listed here gets automatic metadata and is appended seamlessly.
TASK_META: dict[str, dict[str, Any]] = {
    "modadd": {
        "order": 0,
        "label": "ℤ₁₁₃",
        "fullName": "Modular Addition (mod 113)",
        "size": 113,
        "pairs": 113 * 113,
        "maxIrrep": 1,
        "abelian": True,
        "family": "Cyclic Abelian",
        "operation": "(a + b) mod 113",
        "desc": "Commutative cyclic group of prime order 113. Every irreducible representation is 1-dimensional (complex Fourier characters).",
    },
    "z11xz11": {
        "order": 1,
        "label": "ℤ₁₁ × ℤ₁₁",
        "fullName": "2D Torus Addition (mod 11)",
        "size": 121,
        "pairs": 121 * 121,
        "maxIrrep": 1,
        "abelian": True,
        "family": "Non-cyclic Abelian",
        "operation": "(a₁+b₁, a₂+b₂) mod 11",
        "desc": "Commutative, non-cyclic direct product of two cyclic groups. Still purely 1-dimensional irreps, now indexed by 2D frequencies.",
    },
    "d60": {
        "order": 2,
        "label": "D₆₀",
        "fullName": "Dihedral Group (60-gon)",
        "size": 120,
        "pairs": 120 * 120,
        "maxIrrep": 2,
        "abelian": False,
        "family": "Dihedral",
        "operation": "rⁱ sᵃ · rʲ sᵇ (sr = r⁻¹s)",
        "desc": "Rotations and reflections of a regular 60-gon. Non-commutative, but has an index-2 cyclic subgroup; all non-trivial irreps are 2×2 rotations.",
    },
    "z37k3": {
        "order": 3,
        "label": "ℤ₃₇ ⋊ C₃",
        "fullName": "Affine mod 37 (k = 3)",
        "size": 111,
        "pairs": 111 * 111,
        "maxIrrep": 3,
        "abelian": False,
        "family": "Semidirect Affine",
        "operation": "x ↦ a x + b (mod 37, a³=1)",
        "desc": "Composition of affine maps mod 37 with cubic scaling roots. First threshold where non-Abelian 3×3 irreps appear.",
    },
    "z29k4": {
        "order": 4,
        "label": "ℤ₂₉ ⋊ C₄",
        "fullName": "Affine mod 29 (k = 4)",
        "size": 116,
        "pairs": 116 * 116,
        "maxIrrep": 4,
        "abelian": False,
        "family": "Semidirect Affine",
        "operation": "x ↦ a x + b (mod 29, a⁴=1)",
        "desc": "Composition of affine maps mod 29 with order-4 multiplicative subgroup. Largest irreducible representations are 4×4 matrices.",
    },
    "z19k6": {
        "order": 5,
        "label": "ℤ₁₉ ⋊ C₆",
        "fullName": "Affine mod 19 (k = 6)",
        "size": 114,
        "pairs": 114 * 114,
        "maxIrrep": 6,
        "abelian": False,
        "family": "Semidirect Affine",
        "operation": "x ↦ a x + b (mod 19, a⁶=1)",
        "desc": "Composition of affine maps mod 19 with order-6 scaling subgroup. Requires 6×6 matrix representations.",
    },
    "s5": {
        "order": 6,
        "label": "S₅",
        "fullName": "Symmetric Group (5 elements)",
        "size": 120,
        "pairs": 120 * 120,
        "maxIrrep": 6,
        "abelian": False,
        "family": "Symmetric (Non-solvable)",
        "operation": "(σ ∘ τ)(i) = σ(τ(i))",
        "desc": "All 120 permutations of 5 points. Non-solvable, rich representation spectrum (dims 1, 1, 4, 4, 5, 5, 6).",
    },
    "f110": {
        "order": 7,
        "label": "Aff(𝔽₁₁)",
        "fullName": "Frobenius Group F₁₁₀",
        "size": 110,
        "pairs": 110 * 110,
        "maxIrrep": 10,
        "abelian": False,
        "family": "Full Affine (Frobenius)",
        "operation": "x ↦ a x + b (mod 11, a ≠ 0)",
        "desc": "Full affine group over 𝔽₁₁. Extremely non-Abelian: almost all non-trivial structure sits inside a single massive 10×10 irreducible representation.",
    },
}

ARM_META: dict[str, dict[str, Any]] = {
    "gsquare": {
        "order": 0,
        "label": "gsquare",
        "title": "Geometric Square (Cl(8,0))",
        "formula": "h ↦ (1/√S) Φ⁻¹(Φ(h) · Φ(h))",
        "color": "#22d3ee",
        "category": "geometric",
        "blockParams": 0,
        "short": "Associative geometric product h·h in Cl(8,0) ≅ M₁₆(ℝ)",
    },
    "scrambled": {
        "order": 1,
        "label": "scrambled",
        "title": "Scrambled Matrix Square",
        "formula": "outᵢⱼ = Σₖ sᵢⱼₖ Xᵢₖ Xₖⱼ / √S  (s ∈ ±1)",
        "color": "#f59e0b",
        "category": "control",
        "blockParams": 0,
        "short": "Same S³ sparsity & bilinear mixing as gsquare, but random ±1 signs break associativity",
    },
    "square": {
        "order": 2,
        "label": "square",
        "title": "Coordinate Square",
        "formula": "hᵢ ↦ hᵢ²",
        "color": "#a78bfa",
        "category": "baseline",
        "blockParams": 0,
        "short": "Elementwise quadratic (aᵢ + bᵢ)² — commutative 1D cross-terms",
    },
    "relu": {
        "order": 3,
        "label": "relu",
        "title": "Coordinate ReLU",
        "formula": "hᵢ ↦ max(0, hᵢ)",
        "color": "#fb7185",
        "category": "baseline",
        "blockParams": 0,
        "short": "Standard elementwise piecewise-linear MLP nonlinearity",
    },
    "xor-scrambled": {
        "order": 4,
        "label": "xor-scrambled",
        "title": "XOR-Scrambled Blade Product",
        "formula": "outₖ = (1/S) Σᵢ sₖᵢ h_{k⊕i} hᵢ",
        "color": "#fb923c",
        "category": "control",
        "blockParams": 0,
        "short": "Blade Cayley table with randomized ±1 signs (breaks associativity in blade basis)",
    },
}


def git_info() -> dict[str, str]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip()
        return {"commit": sha, "branch": branch}
    except Exception:
        return {"commit": "unknown", "branch": "unknown"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def held_from(row: dict[str, Any], part: str = "test") -> int | None:
    col = 2 + ("train", "val", "test").index(part)
    curve = row.get("curve") or []
    streak = 0
    for idx, pt in enumerate(curve):
        streak = streak + 1 if pt[col] >= TARGET else 0
        if streak >= HOLD:
            return int(curve[idx - HOLD + 1][0])
    return None


def compress_curve(curve: list[list[float]], max_points: int = 55) -> list[list[float]]:
    """Keep all key transition points while bounding curve length for crisp 60fps rendering."""
    if len(curve) <= max_points:
        return curve
    # Always preserve first 10 points, last 6 points, and regions where val/test acc changes rapidly
    n = len(curve)
    keep = set(range(min(10, n))) | set(range(max(0, n - 6), n))
    for i in range(1, n - 1):
        prev_t, cur_t, next_t = curve[i - 1][4], curve[i][4], curve[i + 1][4]
        if abs(cur_t - prev_t) >= 0.04 or abs(next_t - cur_t) >= 0.04:
            keep.add(i)
    # Fill remaining budget uniformly across indices
    remaining = max(0, max_points - len(keep))
    if remaining > 0:
        step = max(1, n // (remaining + 1))
        for i in range(0, n, step):
            keep.add(i)
    indices = sorted(keep)
    if len(indices) > max_points + 12:
        # Uniform thin while preserving endpoints
        stride = len(indices) / max_points
        indices = sorted({indices[0], indices[-1], *(indices[int(k * stride)] for k in range(max_points))})
    return [curve[i] for i in indices]


def compute_median_curve(runs: list[dict[str, Any]]) -> list[list[float]]:
    """Compute step-aligned median [step, loss, train, val, test] across seeds.

    Runs that early-stopped at step T carry forward their final accuracies/loss to later steps
    so the median curve reflects the converged ensemble rather than dropping finished seeds.
    """
    if not runs:
        return []
    curves = [r.get("curve") or [] for r in runs if r.get("curve")]
    if not curves:
        return []
    all_steps = sorted({int(pt[0]) for c in curves for pt in c})
    # Cap step grid for long runs
    if len(all_steps) > 70:
        early = [s for s in all_steps if s <= 1500]
        late = [s for s in all_steps if s > 1500]
        if len(late) > 40:
            stride = max(1, len(late) // 40)
            late = late[::stride] + ([late[-1]] if late[-1] != late[::stride][-1] else [])
        all_steps = sorted(set(early + late))

    indexed = [{int(pt[0]): pt for pt in c} for c in curves]
    last_pts = [c[-1] for c in curves]
    last_steps = [int(c[-1][0]) for c in curves]

    out = []
    for s in all_steps:
        vals_loss, vals_tr, vals_va, vals_te = [], [], [], []
        for idx_map, lp, ls in zip(indexed, last_pts, last_steps):
            pt = idx_map.get(s)
            if pt is None:
                if s >= ls:
                    pt = lp
                else:
                    continue
            vals_loss.append(pt[1])
            vals_tr.append(pt[2])
            vals_va.append(pt[3])
            vals_te.append(pt[4])
        if vals_te:
            out.append([
                s,
                round(statistics.median(vals_loss), 5),
                round(statistics.median(vals_tr), 4),
                round(statistics.median(vals_va), 4),
                round(statistics.median(vals_te), 4),
            ])
    return out


def parse_markdown_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    table_lines = [ln.strip() for ln in lines if ln.strip().startswith("|")]
    if len(table_lines) < 3:
        return [], []
    headers = [c.strip() for c in table_lines[0].strip("|").split("|")]
    rows = []
    for ln in table_lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(cells)
    return headers, rows


def try_float(val: str) -> float | None:
    try:
        return float(val.strip().strip("*`").rstrip("s").replace(",", ""))
    except (ValueError, TypeError, AttributeError):
        return None


def parse_mean_std(val: str) -> dict[str, float] | None:
    cleaned = val.strip().strip("*`")
    if "±" in cleaned:
        parts = cleaned.split("±", 1)
        m, s = try_float(parts[0]), try_float(parts[1])
        if m is not None and s is not None:
            return {"mean": m, "std": s}
    m = try_float(cleaned)
    return {"mean": m, "std": 0.0} if m is not None else None


def parse_md_sections(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    sections: dict[str, list[str]] = {"_preamble": []}
    cur = "_preamble"
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("## "):
            cur = ln[3:].strip()
            sections[cur] = []
        else:
            sections[cur].append(ln)
    return sections


def _parse_sample_eff_md(path: Path) -> dict[str, Any]:
    secs = parse_md_sections(path)
    out: dict[str, Any] = {"ns": [], "rows": []}
    for title, lines in secs.items():
        if "test final accuracy" in title.lower() or "exact sequence match" in title.lower():
            hdr, rows = parse_markdown_table(lines)
            if not hdr:
                continue
            n_cols = [(i, int(h.split("=")[1])) for i, h in enumerate(hdr) if h.startswith("N=")]
            out["ns"] = [n for _, n in n_cols]
            for r in rows:
                if len(r) < 4:
                    continue
                vals = {}
                for idx, n_val in n_cols:
                    if idx < len(r):
                        ms = parse_mean_std(r[idx])
                        if ms is not None:
                            vals[str(n_val)] = ms
                out["rows"].append({
                    "arm": r[0].strip("`"),
                    "params": int(try_float(r[2]) or 0) if len(r) > 2 else None,
                    "values": vals,
                    "timeSec": try_float(r[-1]) if len(r) > 3 else None,
                })
            break
    return out


def _parse_algebra_n_md(path: Path) -> dict[str, Any]:
    secs = parse_md_sections(path)
    out: dict[str, Any] = {"algebras": [], "rows": []}
    for title, lines in secs.items():
        if "test final accuracy" in title.lower():
            hdr, rows = parse_markdown_table(lines)
            if not hdr:
                continue
            out["algebras"] = hdr[1:]
            for r in rows:
                out["rows"].append({
                    "arm": r[0].strip("`"),
                    "values": [parse_mean_std(c) for c in r[1:]],
                })
            break
    return out


def _parse_tinystories_md(path: Path) -> dict[str, Any]:
    secs = parse_md_sections(path)
    out: dict[str, Any] = {"summary": [], "checkpoints": [], "curves": []}
    for title, lines in secs.items():
        low = title.lower()
        if low.startswith("summary"):
            _, rows = parse_markdown_table(lines)
            for r in rows:
                if len(r) < 7:
                    continue
                out["summary"].append({
                    "arm": r[0].strip("`"),
                    "params": r[1],
                    "bestValLoss": parse_mean_std(r[2]),
                    "bestValPpl": parse_mean_std(r[3]),
                    "finalValPpl": parse_mean_std(r[4]),
                    "tokPerSec": try_float(r[5]),
                    "timeSec": try_float(r[6]),
                })
        elif "sample-efficiency curve" in low:
            hdr, rows = parse_markdown_table(lines)
            out["checkpoints"] = hdr[1:]
            for r in rows:
                out["curves"].append({
                    "arm": r[0].strip("`"),
                    "ppls": [parse_mean_std(c) for c in r[1:]],
                })
    return out


def _parse_spacetime_seq_md(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    _, rows = parse_markdown_table(path.read_text(encoding="utf-8").splitlines())
    out = []
    for r in rows:
        if len(r) < 6:
            continue
        out.append({
            "arm": r[0].strip("`"),
            "algebra": r[1],
            "params": int(try_float(r[2]) or 0),
            "s5_seq": parse_mean_std(r[3]),
            "oh_pose": parse_mean_std(r[4]),
            "timeSec": try_float(r[5]),
        })
    return out


def _count_jsonl_under(directory: Path, fallback: int) -> int:
    if not directory.exists():
        return 0
    total = 0
    for jf in directory.rglob("*.jsonl"):
        total += len(load_jsonl(jf))
    return total if total > 0 else fallback


def _parse_phase4_seq_md(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    _, rows = parse_markdown_table(path.read_text(encoding="utf-8").splitlines())
    out = []
    for r in rows:
        if len(r) < 8:
            continue
        out.append({
            "group": r[0],
            "arm": r[1].strip("`"),
            "params": int(try_float(r[2]) or 0),
            "s5_seq": parse_mean_std(r[3]),
            "s5_ood": parse_mean_std(r[4]),
            "oh_pose": parse_mean_std(r[5]),
            "oh_ood": parse_mean_std(r[6]),
            "timeSec": try_float(r[7]),
        })
    return out


def _parse_gate_probes_md(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Extracts learned per-layer blend gates g_h = σ(γ_h) from probe markdown."""
    if not path.exists():
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    cur_arm: str | None = None
    cur_layer: int | None = None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("# ") and "`" in ln:
            m = re.search(r"`([^`]+)`(?:\s+on\s+`([^`]+)`)?", ln)
            if m:
                cur_arm = f"{m.group(1)}@{m.group(2)}" if m.group(2) else m.group(1)
        elif ln.startswith("## Layer "):
            m = re.match(r"## Layer (\d+)", ln)
            if m:
                cur_layer = int(m.group(1))
        elif "Learned blend gates" in ln and cur_arm is not None and cur_layer is not None:
            m = re.search(r"mean=`([0-9.]+)`.*`\[([^\]]+)\]`", ln)
            if m:
                vals = [float(x.strip()) for x in m.group(2).split(",") if x.strip()]
                out.setdefault(cur_arm, []).append({
                    "layer": cur_layer,
                    "mean": float(m.group(1)),
                    "gates": vals,
                })
    return out


def collect_phase5(results_dir: Path) -> dict[str, Any]:
    """Ingest Phase 5A (FineWeb-Edu 50M) and Phase 5B/5C (Code+Math+Prose 50M) runs & probes."""
    p5a_dir = results_dir / "phase5_fineweb_50m"
    p5b_dir = results_dir / "phase5b_codemath_50m"

    p5a_runs = load_jsonl(p5a_dir / "runs.jsonl")
    p5b_runs = load_jsonl(p5b_dir / "runs.jsonl")

    p5a_deep: dict[str, Any] = {}
    dp_path = p5a_dir / "deep_probes" / "deep_probes.json"
    if dp_path.exists():
        raw_dp = json.loads(dp_path.read_text(encoding="utf-8"))
        for arm, info in raw_dp.get("arms", {}).items():
            p5a_deep[arm] = {
                "inductionAcc": info.get("induction_copy", {}).get("acc"),
                "corrGateInd": (info.get("circuit_atlas") or {}).get("corr_gate_induction"),
                "hellaswagNorm": (info.get("hellaswag") or {}).get("acc_norm"),
                "prosePpl": ((info.get("causal_ablations") or {}).get("learned") or {}).get("prose_ppl"),
                "rankL7": (info.get("anatomy", {}).get("layers") or [{}])[-1].get("effective_rank"),
                "g0ByLayer": [lay["q_grades"][0] for lay in info.get("anatomy", {}).get("layers", [])],
                "l4TenseCos": info.get("constellation", {}).get("L4_Q", {}).get("relations", {}).get("verb_tense", {}).get("subspace_cos", {}).get("full"),
            }

    p5a_summary = []
    for r in p5a_runs:
        arm = r["arm"]
        dp = p5a_deep.get(arm, {})
        p5a_summary.append({
            "arm": arm,
            "params": r.get("params_total"),
            "valLoss": r.get("best_val_loss"),
            "valPpl": r.get("best_val_ppl"),
            "tokS": r.get("tok_per_s"),
            "inductionAcc": dp.get("inductionAcc"),
            "corrGateInd": dp.get("corrGateInd"),
            "hellaswagNorm": dp.get("hellaswagNorm"),
            "prosePpl": dp.get("prosePpl"),
            "rankL7": dp.get("rankL7"),
            "g0ByLayer": dp.get("g0ByLayer", []),
            "l4TenseCos": dp.get("l4TenseCos"),
        })

    p5b_probes: dict[str, Any] = {}
    cm_path = p5b_dir / "probes" / "codemath_probes.json"
    if cm_path.exists():
        raw_cm = json.loads(cm_path.read_text(encoding="utf-8"))
        for arm, info in raw_cm.items():
            dg = info.get("domain_geometry") or {}
            p5b_probes[arm] = {
                "inductionAcc": info.get("induction_copy", {}).get("acc"),
                "corrGateInd": info.get("corr_gate_induction"),
                "pySyntaxMargin": info.get("code_math_probes", {}).get("python_syntax_logic", {}).get("mean_margin"),
                "pySyntaxAcc": info.get("code_math_probes", {}).get("python_syntax_logic", {}).get("acc"),
                "pyVarMargin": info.get("code_math_probes", {}).get("python_var_tracking", {}).get("mean_margin"),
                "mathAcc": info.get("code_math_probes", {}).get("math_arithmetic_algebra", {}).get("acc"),
                "g0Code": (dg.get("code") or {}).get("mean_g0"),
                "g0Math": (dg.get("math") or {}).get("mean_g0"),
                "g0Prose": (dg.get("prose") or {}).get("mean_g0"),
            }

    p5b_summary = []
    for r in p5b_runs:
        arm = r["arm"]
        dom = r.get("best_domain_val_loss") or {}
        pr = p5b_probes.get(arm, {})
        p5b_summary.append({
            "arm": arm,
            "params": r.get("params_total"),
            "valMix": r.get("best_val_loss"),
            "valCode": dom.get("code"),
            "valMath": dom.get("math"),
            "valProse": dom.get("prose"),
            "tokS": r.get("tok_per_s"),
            "inductionAcc": pr.get("inductionAcc"),
            "corrGateInd": pr.get("corrGateInd"),
            "pySyntaxMargin": pr.get("pySyntaxMargin"),
            "pyVarMargin": pr.get("pyVarMargin"),
            "mathAcc": pr.get("mathAcc"),
            "g0Code": pr.get("g0Code"),
            "g0Math": pr.get("g0Math"),
            "g0Prose": pr.get("g0Prose"),
        })

    return {
        "runCounts": {
            "phase5a_fineweb_50m": len(p5a_runs),
            "phase5b_codemath_50m": len(p5b_runs),
        },
        "kernelBench": [
            {"label": "RealM4Kernel (old)", "ms": 4.05, "speedup": 1.00},
            {"label": "NativeM4 bmm (compile)", "ms": 3.49, "speedup": 1.16},
            {"label": "m4_geo_gate fused (compile)", "ms": 1.64, "speedup": 2.47},
            {"label": "NativeM4 unrolled (compile)", "ms": 0.94, "speedup": 4.31},
            {"label": "NativeM4 Triton (eager)", "ms": 0.84, "speedup": 4.80},
        ],
        "fineweb50m": p5a_summary,
        "codemath50m": p5b_summary,
    }


def collect_phase6(results_dir: Path) -> dict[str, Any]:
    """Collect Phase 6 (124M GPT-2 Small x 2.5B tokens) runs, probes, 12L circuit, and causal surgery."""
    p6_dir = results_dir / "phase6_codemath_124m"
    p6_runs = load_jsonl(p6_dir / "runs.jsonl")

    pr_arms: dict[str, Any] = {}
    pr_path = p6_dir / "probes" / "probes_124m.json"
    if pr_path.exists():
        pr_arms = (json.loads(pr_path.read_text(encoding="utf-8"))).get("arms") or {}

    deep_arms: dict[str, Any] = {}
    dp_path = p6_dir / "deep_probes" / "deep_probes_124m.json"
    if dp_path.exists():
        deep_arms = json.loads(dp_path.read_text(encoding="utf-8"))

    arms_summary = []
    for r in p6_runs:
        arm = r["arm"]
        dom = r.get("best_domain_val_loss") or {}
        pr = pr_arms.get(arm) or {}
        dp = deep_arms.get(arm) or {}
        p60 = pr.get("probes") or {}
        dg = pr.get("domain_geometry") or {}
        traces = dp.get("domain_traces") or {}
        base_ppls = dp.get("baseline_ppls") or {}
        surgery_raw = dp.get("causal_surgery") or {}
        surgery = {}
        for k in ("baseline", "freeze_token_gates", "stage1_copy_L0_4", "stage2_compose_L5_7", "stage3_copy_L8_11", "top8_ind_compose"):
            if k in surgery_raw:
                sv = surgery_raw[k]
                surgery[k] = {
                    "codePpl": sv.get("ppls", {}).get("code"),
                    "mathPpl": sv.get("ppls", {}).get("math"),
                    "prosePpl": sv.get("ppls", {}).get("prose"),
                    "indAcc": sv.get("induction_acc"),
                    "mathAlgAcc": sv.get("math_alg", {}).get("acc"),
                    "mathAlgMargin": sv.get("math_alg", {}).get("mean_margin"),
                    "noncommAcc": sv.get("noncomm_order", {}).get("acc"),
                    "noncommMargin": sv.get("noncomm_order", {}).get("mean_margin"),
                }

        math_tr = traces.get("math") or {}
        code_tr = traces.get("code") or {}
        prose_tr = traces.get("prose") or {}

        arms_summary.append({
            "arm": arm,
            "params": r.get("params_total"),
            "valMix": r.get("best_val_loss"),
            "valPpl": r.get("best_val_ppl"),
            "valCode": dom.get("code"),
            "valMath": dom.get("math"),
            "valProse": dom.get("prose"),
            "tokS": r.get("tok_per_s"),
            "hellaswagAcc": (pr.get("hellaswag_2k") or {}).get("acc_norm"),
            "inductionAcc": (pr.get("induction_copy") or {}).get("acc"),
            "corrGateInd": pr.get("corr_gate_induction"),
            "rankL11": (pr.get("l11_rank") or {}).get("effective_rank"),
            "probe60Acc": pr.get("probes_overall_acc"),
            "pySyntaxMargin": (p60.get("python_syntax_logic") or {}).get("mean_margin"),
            "pyVarAcc": (p60.get("python_var_tracking") or {}).get("acc"),
            "pyVarMargin": (p60.get("python_var_tracking") or {}).get("mean_margin"),
            "mathAlgAcc": (p60.get("math_arithmetic_algebra") or {}).get("acc"),
            "mathAlgMargin": (p60.get("math_arithmetic_algebra") or {}).get("mean_margin"),
            "noncommAcc": (p60.get("noncomm_order_reasoning") or {}).get("acc"),
            "noncommMargin": (p60.get("noncomm_order_reasoning") or {}).get("mean_margin"),
            "multihopAcc": (p60.get("multi_hop_entity_tracking") or {}).get("acc"),
            "g0Code": (dg.get("code") or {}).get("mean_g0"),
            "g0Math": (dg.get("math") or {}).get("mean_g0"),
            "g0Prose": (dg.get("prose") or {}).get("mean_g0"),
            "codePpl": base_ppls.get("code"),
            "mathPpl": base_ppls.get("math"),
            "prosePpl": base_ppls.get("prose"),
            "g0ByLayerMath": [round(row[0], 4) for row in (math_tr.get("grades_by_layer") or [])],
            "g0ByLayerCode": [round(row[0], 4) for row in (code_tr.get("grades_by_layer") or [])],
            "g0ByLayerProse": [round(row[0], 4) for row in (prose_tr.get("grades_by_layer") or [])],
            "gateByLayerMath": [round(v, 4) for v in (math_tr.get("layer_mean_gate") or [])],
            "gateByLayerCode": [round(v, 4) for v in (code_tr.get("layer_mean_gate") or [])],
            "gateByLayerProse": [round(v, 4) for v in (prose_tr.get("layer_mean_gate") or [])],
            "causalSurgery": surgery,
        })

    return {
        "runCounts": {
            "phase6_codemath_124m": len(p6_runs),
        },
        "codemath124m": arms_summary,
    }


def collect_phases(results_dir: Path) -> dict[str, Any]:
    p1_oh = _parse_sample_eff_md(results_dir / "phase1_sweep" / "oh_pose" / "sample_eff_report.md")
    p1_s5 = _parse_sample_eff_md(results_dir / "phase1_sweep" / "s5_seq" / "sample_eff_report.md")
    p1_alg = _parse_algebra_n_md(results_dir / "phase1_sweep" / "oh_pose" / "algebra_n_report.md")
    p2_scan = _parse_sample_eff_md(results_dir / "phase2_scan" / "simple" / "simple_report.md")
    p2_ts = _parse_tinystories_md(results_dir / "phase2_tinystories" / "report.md")
    p3_seq = _parse_spacetime_seq_md(results_dir / "phase3_spacetime" / "seq" / "report.md")
    p3_ts = _parse_tinystories_md(results_dir / "phase3_tinystories_spacetime" / "report.md")
    p4a_seq = _parse_phase4_seq_md(results_dir / "phase4_attn" / "seq" / "report.md")
    p4b_ts = _parse_tinystories_md(results_dir / "phase4_tinystories_attn" / "report.md")
    p4c_seq = _parse_phase4_seq_md(results_dir / "phase4c_gated_attn" / "seq_balanced" / "report.md")
    p4c_ts = _parse_tinystories_md(results_dir / "phase4c_tinystories_gated_attn" / "report.md")
    p4c_gates_ts = _parse_gate_probes_md(results_dir / "phase4c_tinystories_gated_attn" / "linguistic_probes.md")
    p4c_gates_seq = _parse_gate_probes_md(results_dir / "phase4c_gated_attn" / "seq_balanced" / "attn_probes.md")

    run_counts = {
        "phase1": _count_jsonl_under(results_dir / "phase1_sweep", 306),
        "phase2_scan": _count_jsonl_under(results_dir / "phase2_scan", 96),
        "phase2_tinystories": _count_jsonl_under(results_dir / "phase2_tinystories", 10),
        "phase3_seq": _count_jsonl_under(results_dir / "phase3_spacetime", 66),
        "phase3_tinystories": _count_jsonl_under(results_dir / "phase3_tinystories_spacetime", 12),
        "phase4a_seq": _count_jsonl_under(results_dir / "phase4_attn", 90),
        "phase4b_tinystories": _count_jsonl_under(results_dir / "phase4_tinystories_attn", 18),
        "phase4c_seq": _count_jsonl_under(results_dir / "phase4c_gated_attn", 96),
        "phase4c_tinystories": _count_jsonl_under(results_dir / "phase4c_tinystories_gated_attn", 7),
    }

    return {
        "runCounts": run_counts,
        "phase1": {
            "oh_pose": p1_oh,
            "s5_seq": p1_s5,
            "algebra_n": p1_alg,
        },
        "phase2_scan": {
            "simple": p2_scan,
        },
        "phase2_tinystories": p2_ts,
        "phase3_seq": p3_seq,
        "phase3_tinystories": p3_ts,
        "phase4a_seq": p4a_seq,
        "phase4b_tinystories": p4b_ts,
        "phase4c_seq": p4c_seq,
        "phase4c_tinystories": p4c_ts,
        "phase4c_gates": {
            "tinystories": p4c_gates_ts,
            "seq": p4c_gates_seq,
        },
        "phase5": collect_phase5(results_dir),
        "phase6": collect_phase6(results_dir),
    }


def parse_exp1_report(path: Path) -> dict[str, Any]:
    """Parse mechanistic analysis tables (Fourier, S5 irreps, CKA, geometric-square, graded) from report.md."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    sections: dict[str, list[str]] = {}
    current = "_preamble"
    sections[current] = []
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        else:
            sections[current].append(line)

    parsed: dict[str, Any] = {}

    # 1. Performance table fallback (useful if final.jsonl is absent)
    if "Time to generalise" in sections:
        hdr, rows = parse_markdown_table(sections["Time to generalise"])
        if rows:
            parsed["performanceTable"] = {"headers": hdr, "rows": rows}

    # 2. Frequency content (modadd)
    for title, lines in sections.items():
        low = title.lower()
        if "frequency content" in low:
            hdr, rows = parse_markdown_table(lines)
            freq_rows = []
            for r in rows:
                if len(r) >= 3:
                    freq_rows.append({
                        "arm": r[0],
                        "effectiveFreqs": try_float(r[1]),
                        "top5Energy": try_float(r[2]),
                    })
            parsed["frequency"] = {"maxFreqs": 56, "rows": freq_rows}

        elif "irreducible representation" in low:
            hdr, rows = parse_markdown_table(lines)
            irrep_names = hdr[1:]
            irrep_rows = []
            for r in rows:
                irrep_rows.append({
                    "arm": r[0],
                    "values": [try_float(v) or 0.0 for v in r[1:]],
                })
            parsed["irreps"] = {"names": irrep_names, "rows": irrep_rows}

        elif "linear cka" in low:
            hdr, rows = parse_markdown_table(lines)
            arms = hdr[1:]
            matrix = []
            for r in rows:
                matrix.append([try_float(v) for v in r[1:]])
            parsed["cka"] = {"arms": arms, "matrix": matrix}

        elif "geometric-square" in low:
            # Contains two markdown tables separated by blank line
            blocks: list[list[str]] = []
            cur_block: list[str] = []
            for ln in lines:
                if ln.strip().startswith("|"):
                    cur_block.append(ln)
                elif cur_block:
                    blocks.append(cur_block)
                    cur_block = []
            if cur_block:
                blocks.append(cur_block)

            gs_info: dict[str, Any] = {}
            if len(blocks) >= 1:
                hdr, rows = parse_markdown_table(blocks[0])
                gs_info["grades"] = hdr[1:]
                for r in rows:
                    label = r[0].lower()
                    vals = [try_float(v) or 0.0 for v in r[1:]]
                    if "untrained" in label:
                        gs_info["untrainedGrades"] = vals
                    elif "trained" in label:
                        gs_info["trainedGrades"] = vals
            if len(blocks) >= 2:
                _, rows = parse_markdown_table(blocks[1])
                metrics = []
                for r in rows:
                    if len(r) >= 3:
                        metrics.append({
                            "label": r[0],
                            "trained": try_float(r[1]),
                            "untrained": try_float(r[2]),
                        })
                gs_info["metrics"] = metrics
            parsed["gsquareDiagnostics"] = gs_info

        elif "graded-square" in low:
            hdr, rows = parse_markdown_table(lines)
            parsed["gradedWeights"] = {
                "groups": hdr[1:],
                "rows": [{"arm": r[0], "values": [try_float(v) or 0.0 for v in r[1:]]} for r in rows],
            }

    return parsed


def holds_down_to(held: dict[float, tuple[int, int]], majority: bool = False) -> float | None:
    lowest = None
    for f in sorted(held, reverse=True):
        count, total = held[f]
        if count < total and not (majority and 2 * count > total):
            break
        lowest = f
    return lowest


def build_exp1_entry(exp_dir: Path) -> dict[str, Any]:
    name = exp_dir.name
    final_rows = load_jsonl(exp_dir / "final.jsonl")
    stage2_rows = load_jsonl(exp_dir / "stage2.jsonl")
    tune_rows = load_jsonl(exp_dir / "tune.jsonl")
    report_data = parse_exp1_report(exp_dir / "report.md")

    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in final_rows:
        by_arm[row["arm"]].append(row)

    arms_summary: dict[str, Any] = {}
    arm_order = sorted(by_arm.keys(), key=lambda a: (ARM_META.get(a, {}).get("order", 99), a))

    for arm in arm_order:
        runs = sorted(by_arm[arm], key=lambda r: r["seed"])
        held_steps = sorted(s for r in runs if (s := held_from(r, "test")) is not None)
        touched = sum(1 for r in runs if r.get("to_99_test") is not None)
        arms_summary[arm] = {
            "arm": arm,
            "blockParams": runs[0].get("block_params", 0),
            "totalParams": runs[0].get("params"),
            "lr": runs[0].get("lr"),
            "wd": runs[0].get("wd"),
            "trainFraction": runs[0].get("train_fraction"),
            "generators": runs[0].get("generators", 8),
            "seedsTotal": len(runs),
            "seedsHolding": len(held_steps),
            "seedsTouching": touched,
            "heldMedianStep": round(statistics.median(held_steps)) if held_steps else None,
            "heldMinStep": held_steps[0] if held_steps else None,
            "heldMaxStep": held_steps[-1] if held_steps else None,
            "meanFinalTestAcc": round(statistics.mean(r["test_acc"] for r in runs), 4),
            "medianCurve": compute_median_curve(runs),
            "seedCurves": [
                {
                    "seed": r["seed"],
                    "heldStep": held_from(r, "test"),
                    "finalTestAcc": round(r["test_acc"], 4),
                    "stepsRun": r.get("steps_run"),
                    "curve": compress_curve(r.get("curve") or [], max_points=50),
                }
                for r in runs
            ],
        }

    # Fallback if final.jsonl was missing (e.g. fresh git clone with only report.md)
    if not arms_summary and "performanceTable" in report_data:
        for r in report_data["performanceTable"]["rows"]:
            if len(r) < 8:
                continue
            arm = r[0]
            held_m = re.match(r"(\d+)\s*\((\d+)-(\d+)\)", r[4])
            hold_cnt = r[5].split("/")
            touch_cnt = r[6].split("/")
            arms_summary[arm] = {
                "arm": arm,
                "blockParams": int(r[1]) if r[1].isdigit() else 0,
                "lr": try_float(r[2]),
                "wd": try_float(r[3]),
                "seedsTotal": int(hold_cnt[1]) if len(hold_cnt) == 2 else 7,
                "seedsHolding": int(hold_cnt[0]) if len(hold_cnt) == 2 else 0,
                "seedsTouching": int(touch_cnt[0]) if len(touch_cnt) == 2 else 0,
                "heldMedianStep": int(held_m.group(1)) if held_m else None,
                "heldMinStep": int(held_m.group(2)) if held_m else None,
                "heldMaxStep": int(held_m.group(3)) if held_m else None,
                "meanFinalTestAcc": try_float(r[7]),
                "medianCurve": [],
                "seedCurves": [],
            }
        arm_order = sorted(arms_summary.keys(), key=lambda a: (ARM_META.get(a, {}).get("order", 99), a))

    train_frac = None
    if final_rows:
        train_frac = final_rows[0].get("train_fraction")
    elif name == "modadd":
        train_frac = 0.3
    elif name == "s5":
        train_frac = 0.4

    return {
        "name": name,
        "task": final_rows[0].get("task", name) if final_rows else name,
        "trainFraction": train_frac,
        "generators": final_rows[0].get("generators", 8) if final_rows else 8,
        "runCounts": {
            "tune": len(tune_rows),
            "stage2": len(stage2_rows),
            "final": len(final_rows),
        },
        "armOrder": arm_order,
        "arms": arms_summary,
        "diagnostics": {k: v for k, v in report_data.items() if k != "performanceTable"},
    }


def parse_fraction_report_fallback(path: Path) -> dict[str, Any]:
    """Parse results/fraction/<task>/report.md when final.jsonl is unavailable."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    sections: dict[str, list[str]] = {}
    cur = "_preamble"
    sections[cur] = []
    for ln in text.splitlines():
        if ln.startswith("## "):
            cur = ln[3:].strip()
            sections[cur] = []
        else:
            sections[cur].append(ln)

    cells: dict[str, dict[str, Any]] = defaultdict(dict)
    fractions: list[float] = []
    arms: list[str] = []

    for title, lines in sections.items():
        low = title.lower()
        hdr, rows = parse_markdown_table(lines)
        if not rows:
            continue
        fracs = [try_float(h) for h in hdr[1:]]
        if any(f is not None for f in fracs) and not fractions:
            fractions = [f for f in fracs if f is not None]
        for r in rows:
            arm = r[0]
            if arm not in arms:
                arms.append(arm)
            for f_val, cell_str in zip(fracs, r[1:]):
                if f_val is None or cell_str == "-":
                    continue
                fk = f"{f_val:g}"
                entry = cells[arm].setdefault(fk, {"fraction": f_val})
                if "seeds holding" in low:
                    m = re.match(r"(\d+)/(\d+)(?:\s*\((\d+)\))?", cell_str)
                    if m:
                        entry["seedsHolding"] = int(m.group(1))
                        entry["seedsTotal"] = int(m.group(2))
                        entry["heldMedianStep"] = int(m.group(3)) if m.group(3) else None
                elif "mean final test accuracy" in low:
                    entry["meanFinalTestAcc"] = try_float(cell_str)
                elif "chosen lr" in low:
                    parts = [try_float(p.strip()) for p in cell_str.split(",")]
                    if len(parts) == 2:
                        entry["lr"], entry["wd"] = parts[0], parts[1]

    return {"fractions": fractions, "arms": arms, "cells": dict(cells)}


def build_fraction_entry(task_dir: Path) -> dict[str, Any]:
    task_name = task_dir.name
    final_rows = load_jsonl(task_dir / "final.jsonl")
    select_rows = load_jsonl(task_dir / "select.jsonl")

    if final_rows:
        grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
        for row in final_rows:
            grouped[(row["arm"], float(row["train_fraction"]))].append(row)

        fractions = sorted({float(r["train_fraction"]) for r in final_rows}, reverse=True)
        arms = sorted({r["arm"] for r in final_rows}, key=lambda a: (ARM_META.get(a, {}).get("order", 99), a))

        cells: dict[str, dict[str, Any]] = {}
        frontier: dict[str, dict[str, Any]] = {}

        for arm in arms:
            cells[arm] = {}
            held_map: dict[float, tuple[int, int]] = {}
            for f in fractions:
                runs = sorted(grouped.get((arm, f), []), key=lambda r: r["seed"])
                if not runs:
                    continue
                held_steps = sorted(s for r in runs if (s := held_from(r, "test")) is not None)
                held_map[f] = (len(held_steps), len(runs))
                cells[arm][f"{f:g}"] = {
                    "fraction": f,
                    "seedsHolding": len(held_steps),
                    "seedsTotal": len(runs),
                    "heldMedianStep": round(statistics.median(held_steps)) if held_steps else None,
                    "heldMinStep": held_steps[0] if held_steps else None,
                    "heldMaxStep": held_steps[-1] if held_steps else None,
                    "meanFinalTestAcc": round(statistics.mean(r["test_acc"] for r in runs), 4),
                    "lr": runs[0].get("lr"),
                    "wd": runs[0].get("wd"),
                    "medianCurve": compute_median_curve(runs),
                    "seedCurves": [
                        {
                            "seed": r["seed"],
                            "heldStep": held_from(r, "test"),
                            "finalTestAcc": round(r["test_acc"], 4),
                            "curve": compress_curve(r.get("curve") or [], max_points=42),
                        }
                        for r in runs
                    ],
                }
            most = holds_down_to(held_map, majority=True)
            every = holds_down_to(held_map, majority=False)
            max_tried = max(held_map) if held_map else None
            frontier[arm] = {
                "majority": most,
                "unanimous": every,
                "maxTried": max_tried,
                "failed": most is None,
            }
    else:
        fb = parse_fraction_report_fallback(task_dir / "report.md")
        fractions = fb.get("fractions", [])
        arms = sorted(fb.get("arms", []), key=lambda a: (ARM_META.get(a, {}).get("order", 99), a))
        cells = fb.get("cells", {})
        frontier = {}
        for arm in arms:
            held_map = {
                v["fraction"]: (v.get("seedsHolding", 0), v.get("seedsTotal", 7))
                for v in cells.get(arm, {}).values()
            }
            most = holds_down_to(held_map, majority=True)
            every = holds_down_to(held_map, majority=False)
            frontier[arm] = {
                "majority": most,
                "unanimous": every,
                "maxTried": max(held_map) if held_map else None,
                "failed": most is None,
            }

    return {
        "task": task_name,
        "fractions": fractions,
        "arms": arms,
        "runCounts": {
            "select": len(select_rows),
            "final": len(final_rows),
        },
        "frontier": frontier,
        "cells": cells,
    }


def collect_data(results_dir: Path) -> dict[str, Any]:
    exp1: dict[str, Any] = {}
    fraction_tasks: dict[str, Any] = {}

    if results_dir.exists():
        for child in sorted(results_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name == "fraction":
                for task_dir in sorted(child.iterdir()):
                    if task_dir.is_dir() and not task_dir.name.startswith("."):
                        if (task_dir / "final.jsonl").exists() or (task_dir / "report.md").exists():
                            fraction_tasks[task_dir.name] = build_fraction_entry(task_dir)
            elif child.name.startswith(("phase1_", "phase2_", "phase3_", "phase4", "phase5", "phase6")):
                continue
            else:
                if (child / "final.jsonl").exists() or (child / "report.md").exists():
                    exp1[child.name] = build_exp1_entry(child)

    # Sort fraction tasks by canonical algebraic order, appending unknown new tasks cleanly
    task_order = sorted(
        fraction_tasks.keys(),
        key=lambda t: (TASK_META.get(t, {}).get("order", 99), t),
    )

    # Discover all arms across all experiments
    discovered_arms: set[str] = set()
    for e in exp1.values():
        discovered_arms.update(e["armOrder"])
    for f in fraction_tasks.values():
        discovered_arms.update(f["arms"])
    arm_order = sorted(discovered_arms, key=lambda a: (ARM_META.get(a, {}).get("order", 99), a))

    # Build arm metadata including dynamic metadata for newly added arms
    extra_palette = ["#34d399", "#38bdf8", "#e879f9", "#facc15", "#818cf8", "#fb7185"]
    arms_meta: dict[str, Any] = {}
    extra_idx = 0
    for arm in arm_order:
        if arm in ARM_META:
            arms_meta[arm] = ARM_META[arm]
        else:
            color = extra_palette[extra_idx % len(extra_palette)]
            extra_idx += 1
            arms_meta[arm] = {
                "order": 50 + extra_idx,
                "label": arm,
                "title": arm.replace("-", " ").title(),
                "formula": f"block({arm})",
                "color": color,
                "category": "extended",
                "blockParams": None,
                "short": f"Custom experimental block arm: {arm}",
            }

    # Build task metadata including dynamic fallback for any new tasks
    tasks_meta: dict[str, Any] = {}
    for idx, t in enumerate(task_order):
        if t in TASK_META:
            tasks_meta[t] = TASK_META[t]
        else:
            tasks_meta[t] = {
                "order": 50 + idx,
                "label": t,
                "fullName": f"Group Task ({t})",
                "size": None,
                "pairs": None,
                "maxIrrep": None,
                "abelian": None,
                "family": "Custom Group",
                "operation": t,
                "desc": f"Automatically ingested group task from results/fraction/{t}.",
            }
    # Ensure exp1 tasks also exist in tasks_meta
    for e in exp1.values():
        t = e["task"]
        if t not in tasks_meta and t in TASK_META:
            tasks_meta[t] = TASK_META[t]

    phases = collect_phases(results_dir)

    total_runs = 0
    for e in exp1.values():
        total_runs += sum(e["runCounts"].values())
    for f in fraction_tasks.values():
        total_runs += sum(f["runCounts"].values())
    total_runs += sum(phases["runCounts"].values())
    p5_runs = sum(phases.get("phase5", {}).get("runCounts", {}).values())
    p6_runs = sum(phases.get("phase6", {}).get("runCounts", {}).values())
    total_runs += p5_runs + p6_runs

    return {
        "meta": {
            "generatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "git": git_info(),
            "totalRunsIngested": total_runs,
            "phaseRunsIngested": sum(phases["runCounts"].values()) + p5_runs + p6_runs,
            "exp1Count": len(exp1),
            "fractionTaskCount": len(task_order),
            "armCount": len(arm_order),
            "targetAcc": TARGET,
            "holdEvals": HOLD,
            "evalEvery": 50,
            "refreshCommand": "python3 scripts/build_presentation.py",
        },
        "armOrder": arm_order,
        "armsMeta": arms_meta,
        "taskOrder": task_order,
        "tasksMeta": tasks_meta,
        "exp1": exp1,
        "fraction": fraction_tasks,
        "phases": phases,
    }


def extract_intuitive_data(data: dict[str, Any]) -> dict[str, Any]:
    """Return the compact (~15 KB) data slice needed by the standalone intuitive deck."""
    compact_fraction: dict[str, Any] = {}
    for task, entry in data.get("fraction", {}).items():
        compact_cells: dict[str, Any] = {}
        for arm, by_frac in entry.get("cells", {}).items():
            compact_cells[arm] = {
                fk: {
                    "seedsHolding": cell.get("seedsHolding", 0),
                    "heldMedianStep": cell.get("heldMedianStep"),
                }
                for fk, cell in by_frac.items()
            }
        compact_fraction[task] = {
            "frontier": entry.get("frontier", {}),
            "cells": compact_cells,
        }

    phases = data.get("phases", {})
    return {
        "meta": {
            "generatedAt": data.get("meta", {}).get("generatedAt"),
            "totalRunsIngested": data.get("meta", {}).get("totalRunsIngested", 0),
        },
        "taskOrder": data.get("taskOrder", []),
        "fraction": compact_fraction,
        "phases": {
            "phase3_seq": phases.get("phase3_seq", []),
            "phase4c_seq": phases.get("phase4c_seq", []),
            "phase4c_tinystories": {
                "summary": phases.get("phase4c_tinystories", {}).get("summary", []),
            },
            "phase4c_gates": phases.get("phase4c_gates", {}),
            "phase5": phases.get("phase5", {}),
            "phase6": phases.get("phase6", {}),
        },
    }


def build_intuitive_bundle(intuitive_dir: Path, intuitive_json: str) -> Path | None:
    """Write standalone intuitive/data.js and single-file portable geometric-dnn-guide.html."""
    if not intuitive_dir.exists():
        return None
    (intuitive_dir / "data.js").write_text(
        "// Auto-generated by scripts/build_presentation.py — standalone data slice for intuitive guide.\n"
        f"window.GDNN_DATA = {intuitive_json};\n",
        encoding="utf-8",
    )

    idx_path = intuitive_dir / "index.html"
    css_path = intuitive_dir / "styles.css"
    app_path = intuitive_dir / "app.js"
    if not (idx_path.exists() and css_path.exists() and app_path.exists()):
        return None

    html = idx_path.read_text(encoding="utf-8")
    css = css_path.read_text(encoding="utf-8")
    app = app_path.read_text(encoding="utf-8")

    # Inline stylesheet, compact data, and app.js into one portable offline HTML file
    portable = html.replace(
        '<link rel="stylesheet" href="styles.css" />',
        f"<style>\n{css}\n</style>",
    ).replace(
        '<script src="data.js"></script>',
        f"<script>\nwindow.GDNN_DATA = {intuitive_json};\n</script>",
    ).replace(
        '<script src="app.js"></script>',
        f"<script>\n{app}\n</script>",
    )
    bundle_path = intuitive_dir / "geometric-dnn-guide.html"
    bundle_path.write_text(portable, encoding="utf-8")
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="Path to results/ directory")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Path to presentation/ output directory")
    args = parser.parse_args()

    data = collect_data(args.results)
    args.out.mkdir(parents=True, exist_ok=True)

    json_str = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    (args.out / "data.json").write_text(json_str + "\n", encoding="utf-8")
    (args.out / "data.js").write_text(
        "// Auto-generated by scripts/build_presentation.py — do not edit by hand.\n"
        f"window.GDNN_DATA = {json_str};\n",
        encoding="utf-8",
    )

    intuitive_json = json.dumps(extract_intuitive_data(data), separators=(",", ":"), ensure_ascii=False)
    bundle_path = build_intuitive_bundle(args.out / "intuitive", intuitive_json)
    bundle_info = (
        f"  - Standalone intuitive data.js = {len(intuitive_json)/1024:.1f} KB, "
        f"single-file bundle = {bundle_path.stat().st_size/1024:.1f} KB ({bundle_path.name})\n"
        if bundle_path
        else ""
    )

    m = data["meta"]
    print(
        f"Built presentation data in {args.out}:\n"
        f"  - Experiment 1 tasks: {list(data['exp1'].keys())}\n"
        f"  - Experiment 1b groups ({m['fractionTaskCount']}): {data['taskOrder']}\n"
        f"  - Phases 1–4 runs ingested: {m['phaseRunsIngested']:,} ({data['phases']['runCounts']})\n"
        f"  - Arms discovered ({m['armCount']}): {data['armOrder']}\n"
        f"  - Total training runs ingested: {m['totalRunsIngested']:,}\n"
        f"  - Bundle size: data.js = {len(json_str)/1024:.1f} KB\n"
        f"{bundle_info}"
    )


if __name__ == "__main__":
    main()
