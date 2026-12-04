"""Phase 3A: Head-to-head signature sweep comparing Cl(3,1), Cl(1,3), Cl(2,2), Cl(4,0), and Cl(3,0).

Tests two clean hypotheses on discrete-token sequence composition (s5_seq and oh_pose):
1. Representation theory: S_5 has a 4D standard real irrep. Does Cl(3,1) ≅ M_4(R) (and Cl(2,2) ≅ M_4(R))
   outperform Cl(4,0) ≅ M_2(H) and Cl(1,3) ≅ M_2(H) at exact D=16 iso-parameter budget?
2. Minkowski geometry: How do Cl(3,1) and Cl(1,3) sandwich blocks organize timelike/spacelike vectors
   and hyperbolic boost vs. spatial rotation bivectors?
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..probes import format_internal_probe_markdown, probe_transformer_internals
from .seq_clifford import make_sequence_task, train_one

DEFAULT_SPECS = (
    ("dense-swiglu", "dense-swiglu", 3, 0),
    ("geoglu[Cl(3,0) M2(C)]", "dense-geoglu", 3, 0),
    ("geoglu[Cl(4,0) M2(H)]", "dense-geoglu", 4, 0),
    ("geoglu[Cl(3,1) M4(R)]", "dense-geoglu", 4, 1),
    ("geoglu[Cl(1,3) M2(H)]", "dense-geoglu", 4, 3),
    ("geoglu[Cl(2,2) M4(R)]", "dense-geoglu", 4, 2),
    ("scrambled[D=16]", "scrambled-geoglu", 4, 0),
    ("sandwich[Cl(3,0)]", "dense-sandwich", 3, 0),
    ("sandwich[Cl(4,0)]", "dense-sandwich", 4, 0),
    ("sandwich[Cl(3,1)]", "dense-sandwich", 4, 1),
    ("sandwich[Cl(1,3)]", "dense-sandwich", 4, 3),
)


def _ms(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f}±{statistics.stdev(vals):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3A spacetime signature benchmark on sequence tasks")
    parser.add_argument("--tasks", default="s5_seq,oh_pose")
    parser.add_argument("--train-size", type=int, default=2500)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--wd", type=float, default=0.5)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3_spacetime/seq"))
    args = parser.parse_args()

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
            for label, arm, n, q in DEFAULT_SPECS:
                key = (task, label, seed)
                want_probe = seed == seeds[0] and (n - q, q) in ((3, 1), (1, 3))
                if key in done and not want_probe:
                    continue
                res, model = train_one(
                    task_data=data,
                    arm=arm,
                    n=n,
                    q=q,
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
                )
                if key not in done:
                    row = {"label": label, "q": q, **asdict(res)}
                    with log_path.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    rows.append(row)
                    done.add(key)
                if want_probe:
                    pr = probe_transformer_internals(model, data.val.x, data.token_names, n=n, groups=data.token_groups, q=q)
                    probe_md.append(format_internal_probe_markdown(pr, title=f"Spacetime Probe: `{label}` on `{task}`"))
                print(
                    f"[{task:7s} s={seed} {label:24s}] val={res.best_val_acc:.3f} "
                    f"test_fin={res.test_final_acc:.3f} ({res.elapsed_sec:.1f}s)",
                    flush=True,
                )

    # Build clean comparative report across tasks.
    grid: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grid[(r["task"], r["label"])].append(r)

    t_hdr = " | ".join(f"`{t}` Test Final" for t in tasks)
    t_sep = " | ".join(["---:"] * len(tasks))
    lines = [
        f"# Phase 3A: Spacetime & 4D Clifford Signature Sweep (`N={args.train_size}`, seeds `{seeds}`, `steps={args.steps}`)",
        "",
        f"| Architecture & Signature | Real Algebra | Params | {t_hdr} | Mean Time (s) |",
        f"| :--- | :--- | ---: | {t_sep} | ---: |",
    ]
    alg_names = {
        "dense-swiglu": "Diagonal (1D)",
        "geoglu[Cl(3,0) M2(C)]": "$M_2(\\mathbb{C})$ (8D)",
        "geoglu[Cl(4,0) M2(H)]": "$M_2(\\mathbb{H})$ (16D)",
        "geoglu[Cl(3,1) M4(R)]": "$M_4(\\mathbb{R})$ (16D, Minkowski)",
        "geoglu[Cl(1,3) M2(H)]": "$M_2(\\mathbb{H})$ (16D, STA)",
        "geoglu[Cl(2,2) M4(R)]": "$M_4(\\mathbb{R})$ (16D, Neutral)",
        "scrambled[D=16]": "Non-associative (16D)",
        "sandwich[Cl(3,0)]": "$M_2(\\mathbb{C})$ Sandwich",
        "sandwich[Cl(4,0)]": "$M_2(\\mathbb{H})$ Sandwich",
        "sandwich[Cl(3,1)]": "$M_4(\\mathbb{R})$ Minkowski Sandwich",
        "sandwich[Cl(1,3)]": "$M_2(\\mathbb{H})$ STA Sandwich",
    }
    for label, _, _, _ in DEFAULT_SPECS:
        cols = [_ms([r["test_final_acc"] for r in grid[(t, label)]]) for t in tasks]
        all_r = [r for t in tasks for r in grid[(t, label)]]
        p_str = f"{all_r[0]['total_params']:,}" if all_r else "—"
        tm = f"{statistics.mean(r['elapsed_sec'] for r in all_r):.1f}" if all_r else "—"
        lines.append(f"| `{label}` | {alg_names.get(label, '')} | {p_str} | {' | '.join(cols)} | {tm} |")

    report = "\n".join(lines) + "\n"
    (args.out_dir / "report.md").write_text(report)
    if probe_md:
        (args.out_dir / "spacetime_probes.md").write_text("\n".join(probe_md) + "\n")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
