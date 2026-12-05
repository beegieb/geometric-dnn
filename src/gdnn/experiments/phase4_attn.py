"""Phase 4A: Controlled Clifford Attention & Full Clifford Transformer Ablation.

Tests two orthogonal questions on discrete-token algebraic sequence composition (s5_seq and oh_pose):
1. Isolating Clifford Attention (fixed iso-parameter dense-swiglu FFN, zero extra params):
   - std vs diag-gate (1D Hadamard) vs scrambled (8D/16D non-associative) vs
     geo (Q_hat * C) vs geo-res ((C + Q_hat * C)/sqrt(2)) vs sandwich (Q_hat * C * ~Q_hat)
     across Euclidean Cl(3,0) and Minkowski Cl(3,1), plus Spin(3) Rotor-RoPE + value transport.
2. Full Clifford Transformers (Clifford Attention + Clifford GeoGLU FFN):
   - Does composing Clifford Attention with Clifford GeoGLU compound gains on s5_seq and oh_pose,
     and does Spin(p, q) Rotor-RoPE (without absolute pos_emb) unlock OOD length generalization?
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from ..probes import format_internal_probe_markdown, probe_transformer_internals
from .seq_clifford import make_sequence_task, train_one


@dataclass(frozen=True)
class AttnSpec:
    label: str
    group: str
    ffn_arm: str
    n: int
    q: int
    attn_mode: str
    use_rotor_pos: bool = False
    metric_score: bool = False
    drop_abs_pos: bool = False


DEFAULT_SPECS: tuple[AttnSpec, ...] = (
    # Group A: Isolating Attention (fixed dense-swiglu FFN, zero extra params except tiny Rotor-RoPE)
    AttnSpec("std + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "std"),
    AttnSpec("diag-gate + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "diag-gate"),
    AttnSpec("scrambled[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "scrambled"),
    AttnSpec("geo[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "geo"),
    AttnSpec("geo-res[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "geo-res"),
    AttnSpec("sandwich[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "sandwich"),
    AttnSpec("geo[Cl(3,1)] + swiglu", "A: Attn Only", "dense-swiglu", 4, 1, "geo"),
    AttnSpec("scrambled[Cl(4,0)] + swiglu", "A: Attn Only", "dense-swiglu", 4, 0, "scrambled"),
    AttnSpec("rope[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "std", use_rotor_pos=True, drop_abs_pos=True),
    AttnSpec("geo-rope[Cl(3,0)] + swiglu", "A: Attn Only", "dense-swiglu", 3, 0, "geo", use_rotor_pos=True, drop_abs_pos=True),
    # Group B: Full Clifford Transformers (Clifford Attention + Clifford GeoGLU FFN)
    AttnSpec("std + geoglu[Cl(3,0)]", "B: Full Clifford", "dense-geoglu", 3, 0, "std"),
    AttnSpec("geo[Cl(3,0)] + geoglu[Cl(3,0)]", "B: Full Clifford", "dense-geoglu", 3, 0, "geo"),
    AttnSpec("std + geoglu[Cl(3,1)]", "B: Full Clifford", "dense-geoglu", 4, 1, "std"),
    AttnSpec("geo[Cl(3,1)] + geoglu[Cl(3,1)]", "B: Full Clifford", "dense-geoglu", 4, 1, "geo"),
    AttnSpec(
        "geo-rope[Cl(3,1)] + geoglu[Cl(3,1)]",
        "B: Full Clifford",
        "dense-geoglu",
        4,
        1,
        "geo",
        use_rotor_pos=True,
        metric_score=True,
        drop_abs_pos=True,
    ),
)

GATED_SPECS: tuple[AttnSpec, ...] = (
    AttnSpec("std + swiglu", "A: Gated Attn", "dense-swiglu", 3, 0, "std"),
    AttnSpec("diag-res-gate + swiglu", "A: Gated Attn", "dense-swiglu", 3, 0, "diag-res-gate"),
    AttnSpec("scrambled-gate[Cl(3,0)] + swiglu", "A: Gated Attn", "dense-swiglu", 3, 0, "scrambled-gate"),
    AttnSpec("geo-gate[Cl(3,0)] + swiglu", "A: Gated Attn", "dense-swiglu", 3, 0, "geo-gate"),
    AttnSpec("sandwich-gate[Cl(3,0)] + swiglu", "A: Gated Attn", "dense-swiglu", 3, 0, "sandwich-gate"),
    AttnSpec("geo-gate[Cl(3,1)] + swiglu", "A: Gated Attn", "dense-swiglu", 4, 1, "geo-gate"),
    AttnSpec("scrambled-gate[Cl(4,0)] + swiglu", "A: Gated Attn", "dense-swiglu", 4, 0, "scrambled-gate"),
    AttnSpec("geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]", "B: Full Gated", "dense-geoglu", 4, 1, "geo-gate"),
)

PROBE_LABELS = {
    "geo[Cl(3,0)] + swiglu",
    "sandwich[Cl(3,0)] + swiglu",
    "geo[Cl(3,1)] + swiglu",
    "rope[Cl(3,0)] + swiglu",
    "geo[Cl(3,1)] + geoglu[Cl(3,1)]",
    "geo-rope[Cl(3,1)] + geoglu[Cl(3,1)]",
    "diag-res-gate + swiglu",
    "geo-gate[Cl(3,0)] + swiglu",
    "sandwich-gate[Cl(3,0)] + swiglu",
    "geo-gate[Cl(3,1)] + swiglu",
    "geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]",
}


def _ms(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f}±{statistics.stdev(vals):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4A: Controlled Clifford Attention ablation")
    parser.add_argument("--tasks", default="s5_seq,oh_pose")
    parser.add_argument("--train-size", type=int, default=2500)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=0.5)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--preset", choices=("default", "gated"), default="default")
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase4_attn/seq"))
    args = parser.parse_args()

    specs = GATED_SPECS if args.preset == "gated" else DEFAULT_SPECS
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.out_dir / "runs.jsonl"
    existing = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()] if log_path.exists() else []
    done = {(r["task"], r["label"], int(r["seed"])) for r in existing}
    rows = list(existing)

    probe_md: list[str] = []
    for task in tasks:
        for seed in seeds:
            data = make_sequence_task(task=task, train_size=args.train_size, num_ops=4, ood_ops=6, seed=seed)
            for spec in specs:
                key = (task, spec.label, seed)
                want_probe = seed == seeds[0] and spec.label in PROBE_LABELS
                if key in done and not want_probe:
                    continue
                res, model = train_one(
                    task_data=data,
                    arm=spec.ffn_arm,
                    n=spec.n,
                    q=spec.q,
                    d_model=64,
                    layers=3,
                    attn_heads=4,
                    supervise="all",
                    steps=args.steps,
                    batch_size=128,
                    lr=args.lr,
                    wd=args.wd,
                    seed=seed,
                    return_model=True,
                    attn_mode=spec.attn_mode,
                    attn_use_rotor_pos=spec.use_rotor_pos,
                    attn_metric_score=spec.metric_score,
                    attn_rope_base=100.0,
                    drop_abs_pos=spec.drop_abs_pos,
                )
                if key not in done:
                    row = {
                        "label": spec.label,
                        "group": spec.group,
                        "q": spec.q,
                        "attn_mode": spec.attn_mode,
                        "use_rotor_pos": spec.use_rotor_pos,
                        "drop_abs_pos": spec.drop_abs_pos,
                        **asdict(res),
                    }
                    with log_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    rows.append(row)
                    done.add(key)
                if want_probe:
                    pr = probe_transformer_internals(
                        model, data.val.x, data.token_names, n=spec.n, groups=data.token_groups, q=spec.q
                    )
                    probe_md.append(
                        format_internal_probe_markdown(pr, title=f"Attention Probe: `{spec.label}` on `{task}`")
                    )
                print(
                    f"[{task:7s} s={seed} {spec.label:35s}] val={res.best_val_acc:.3f} "
                    f"test_fin={res.test_final_acc:.3f} ood_L6={res.ood_final_acc:.3f} ({res.elapsed_sec:.1f}s)",
                    flush=True,
                )

    grid: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grid[(r["task"], r["label"])].append(r)

    t_hdr = " | ".join(f"`{t}` ID (L=4) | `{t}` OOD (L=6)" for t in tasks)
    t_sep = " | ".join(["---: | ---:"] * len(tasks))
    phase_tag = "Phase 4C: Gated-Residual Clifford Attention" if args.preset == "gated" else "Phase 4A: Clifford Attention & Full Clifford Transformer"
    lines = [
        f"# {phase_tag} Sweep (`N={args.train_size}`, seeds `{seeds}`, `steps={args.steps}`)",
        "",
        f"| Group | Architecture | Params | {t_hdr} | Mean Time (s) |",
        f"| :--- | :--- | ---: | {t_sep} | ---: |",
    ]
    for spec in specs:
        first_rs = grid.get((tasks[0], spec.label), [])
        params = f"{first_rs[0]['total_params']:,}" if first_rs else "—"
        t_cols = []
        times = []
        for t in tasks:
            rs = grid.get((t, spec.label), [])
            t_cols.append(_ms([r["test_final_acc"] for r in rs]))
            t_cols.append(_ms([r["ood_final_acc"] for r in rs]))
            times.extend(r["elapsed_sec"] for r in rs)
        mean_t = f"{statistics.mean(times):.1f}" if times else "—"
        lines.append(f"| {spec.group} | `{spec.label}` | {params} | {' | '.join(t_cols)} | {mean_t} |")

    report_path = args.out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    if probe_md:
        (args.out_dir / "attn_probes.md").write_text("\n\n".join(probe_md) + "\n")
    print(f"\nSaved Phase 4A report -> {report_path}")


if __name__ == "__main__":
    main()
