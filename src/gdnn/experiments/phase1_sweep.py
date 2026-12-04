"""Phase 1 rigorous multi-seed sweep runner (local MPS / CUDA).

Three composable subcommands backed by resumable JSONL logs and strict validation-only selection:
    tune        val-only (lr, wd) grid on seed 0 -> writes best_hparams.json + tune_report.md
    sample-eff  fresh-seed sample-efficiency curve across train sizes -> sample_eff_report.md
    algebra-n   fresh-seed Cl(n, 0) sweep across n in {2, 3, 4} at fixed params -> algebra_n_report.md

Example:
    uv run python -m gdnn.experiments.phase1_sweep tune --task oh_pose --out-dir results/phase1_sweep/oh_pose
    uv run python -m gdnn.experiments.phase1_sweep sample-eff --task oh_pose --from-tune results/phase1_sweep/oh_pose/best_hparams.json --out-dir results/phase1_sweep/oh_pose
    uv run python -m gdnn.experiments.phase1_sweep algebra-n --task oh_pose --from-tune results/phase1_sweep/oh_pose/best_hparams.json --out-dir results/phase1_sweep/oh_pose
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from ..probes import format_internal_probe_markdown, probe_transformer_internals
from .seq_clifford import ARMS, TASKS, make_sequence_task, train_one

DEFAULT_ARMS = (
    "dense-gelu",
    "dense-swiglu",
    "clifford-bladegelu",
    "scrambled-bladegelu",
    "dense-geoglu",
    "dense-geoglu-silu",
    "dense-sandwich",
    "scrambled-geoglu",
)


def _run_key(row: dict) -> tuple:
    return (
        row["stage"],
        row["task"],
        row["arm"],
        int(row["n"]),
        int(row["train_size"]),
        int(row["num_ops"]),
        float(row["lr"]),
        float(row["wd"]),
        int(row["seed"]),
    )


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _fmt_mean_std(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f}±{statistics.stdev(vals):.3f}"


def _parse_list(s: str, cast):
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def cmd_tune(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "tune_runs.jsonl"
    existing = _load_jsonl(log_path)
    done = {_run_key(r) for r in existing}

    arms = _parse_list(args.arms, str)
    lrs = _parse_list(args.lrs, float)
    wds = _parse_list(args.wds, float)

    task_data = make_sequence_task(
        task=args.task,
        train_size=args.train_size,
        num_ops=args.num_ops,
        ood_ops=args.ood_ops,
        seed=args.seed,
    )

    rows = list(existing)
    for arm in arms:
        for lr in lrs:
            for wd in wds:
                key = ("tune", args.task, arm, args.n, args.train_size, args.num_ops, lr, wd, args.seed)
                if key in done:
                    continue
                res = train_one(
                    task_data=task_data,
                    arm=arm,
                    n=args.n,
                    d_model=args.d_model,
                    layers=args.layers,
                    attn_heads=args.attn_heads,
                    supervise=args.supervise,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=lr,
                    wd=wd,
                    seed=args.seed,
                    device=args.device,
                )
                row = {"stage": "tune", "num_ops": args.num_ops, **asdict(res)}
                _append_jsonl(log_path, row)
                rows.append(row)
                done.add(key)
                print(
                    f"[tune {args.task} {arm:20s} lr={lr:<6g} wd={wd:<4g}] "
                    f"val={res.best_val_acc:.3f} test={res.test_final_acc:.3f} ({res.elapsed_sec:.1f}s)"
                )

    # Select best (lr, wd) per arm strictly by validation accuracy (never peeks at test!).
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["stage"] == "tune" and r["task"] == args.task and int(r["n"]) == args.n:
            by_arm[r["arm"]].append(r)

    best_hparams: dict[str, dict] = {}
    lines = [
        f"# Val-Only Tune Report: `{args.task}` (`Cl({args.n}, 0)`, `N={args.train_size}`, `L={args.num_ops}`, `steps={args.steps}`)",
        "",
        "| Arm | Best lr | Best wd | Best Val Final | Test Final (logged) | Params | Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        cands = by_arm.get(arm, [])
        if not cands:
            continue
        best = max(
            cands,
            key=lambda r: (
                r["best_val_acc"],
                -(r["steps_to_99_val"] if r["steps_to_99_val"] is not None else 10**9),
                -r["elapsed_sec"],
            ),
        )
        best_hparams[arm] = {
            "lr": best["lr"],
            "wd": best["wd"],
            "best_val_acc": best["best_val_acc"],
            "tune_train_size": args.train_size,
            "tune_seed": args.seed,
        }
        lines.append(
            f"| `{arm}` | `{best['lr']:g}` | `{best['wd']:g}` | **{best['best_val_acc']:.3f}** | "
            f"{best['test_final_acc']:.3f} | {best['total_params']:,} | {best['elapsed_sec']:.1f} |"
        )

    (out_dir / "best_hparams.json").write_text(json.dumps(best_hparams, indent=2) + "\n")
    (out_dir / "tune_report.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def _load_hparams(from_tune: Path | None, arms: list[str], default_lr: float, default_wd: float) -> dict[str, tuple[float, float]]:
    raw = json.loads(from_tune.read_text()) if (from_tune and from_tune.exists()) else {}
    return {
        arm: (float(raw[arm]["lr"]), float(raw[arm]["wd"])) if arm in raw else (default_lr, default_wd)
        for arm in arms
    }


def cmd_sample_eff(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "sample_eff_runs.jsonl"
    existing = _load_jsonl(log_path)
    done = {_run_key(r) for r in existing}

    arms = _parse_list(args.arms, str)
    train_sizes = _parse_list(args.train_sizes, int)
    seeds = _parse_list(args.seeds, int)
    hparams = _load_hparams(args.from_tune, arms, args.lr, args.wd)

    rows = list(existing)
    for train_size in train_sizes:
        for seed in seeds:
            task_data = make_sequence_task(
                task=args.task,
                train_size=train_size,
                num_ops=args.num_ops,
                ood_ops=args.ood_ops,
                seed=seed,
            )
            for arm in arms:
                lr, wd = hparams[arm]
                key = ("sample-eff", args.task, arm, args.n, train_size, args.num_ops, lr, wd, seed)
                if key in done:
                    continue
                res = train_one(
                    task_data=task_data,
                    arm=arm,
                    n=args.n,
                    d_model=args.d_model,
                    layers=args.layers,
                    attn_heads=args.attn_heads,
                    supervise=args.supervise,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=lr,
                    wd=wd,
                    seed=seed,
                    device=args.device,
                )
                row = {"stage": "sample-eff", "num_ops": args.num_ops, **asdict(res)}
                _append_jsonl(log_path, row)
                rows.append(row)
                done.add(key)
                print(
                    f"[eff {args.task} N={train_size:4d} s={seed} {arm:20s}] "
                    f"val={res.best_val_acc:.3f} test_fin={res.test_final_acc:.3f} "
                    f"test_all={res.test_all_acc:.3f} ({res.elapsed_sec:.1f}s)"
                )

    # Aggregate mean +/- std across fresh seeds per (arm, train_size).
    filt = [
        r for r in rows
        if r["stage"] == "sample-eff"
        and r["task"] == args.task
        and int(r["n"]) == args.n
        and int(r["seed"]) in seeds
        and int(r["train_size"]) in train_sizes
    ]
    grid: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in filt:
        grid[(r["arm"], int(r["train_size"]))].append(r)

    n_hdr = " | ".join(f"N={sz}" for sz in train_sizes)
    sep = " | ".join(["---:"] * len(train_sizes))
    lines = [
        f"# Sample-Efficiency Sweep: `{args.task}` (`Cl({args.n}, 0)`, `L={args.num_ops}`, seeds `{seeds}`, `steps={args.steps}`)",
        "",
        "## Test Final Accuracy (mean ± std over fresh seeds)",
        f"| Arm | (lr, wd) | Params | {n_hdr} | Mean Time (s) |",
        f"| :--- | :--- | ---: | {sep} | ---: |",
    ]
    for arm in arms:
        lr, wd = hparams[arm]
        cols = [_fmt_mean_std([r["test_final_acc"] for r in grid[(arm, sz)]]) for sz in train_sizes]
        all_arm = [r for sz in train_sizes for r in grid[(arm, sz)]]
        params = f"{all_arm[0]['total_params']:,}" if all_arm else "—"
        t_mean = f"{statistics.mean(r['elapsed_sec'] for r in all_arm):.1f}" if all_arm else "—"
        lines.append(f"| `{arm}` | `({lr:g}, {wd:g})` | {params} | {' | '.join(cols)} | {t_mean} |")

    lines += [
        "",
        "## Test All-Position Accuracy (mean ± std over fresh seeds)",
        f"| Arm | {n_hdr} |",
        f"| :--- | {sep} |",
    ]
    for arm in arms:
        cols = [_fmt_mean_std([r["test_all_acc"] for r in grid[(arm, sz)]]) for sz in train_sizes]
        lines.append(f"| `{arm}` | {' | '.join(cols)} |")

    report = "\n".join(lines) + "\n"
    (out_dir / "sample_eff_report.md").write_text(report)
    print("\n" + report)


def cmd_algebra_n(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "algebra_n_runs.jsonl"
    existing = _load_jsonl(log_path)
    done = {_run_key(r) for r in existing}

    arms = _parse_list(args.arms, str)
    ns = _parse_list(args.ns, int)
    seeds = _parse_list(args.seeds, int)
    hparams = _load_hparams(args.from_tune, arms, args.lr, args.wd)

    rows = list(existing)
    probe_md_parts: list[str] = []
    for n in ns:
        for seed in seeds:
            task_data = make_sequence_task(
                task=args.task,
                train_size=args.train_size,
                num_ops=args.num_ops,
                ood_ops=args.ood_ops,
                seed=seed,
            )
            for arm in arms:
                lr, wd = hparams[arm]
                key = ("algebra-n", args.task, arm, n, args.train_size, args.num_ops, lr, wd, seed)
                want_probe = args.probe_seed is not None and seed == args.probe_seed and n == 3
                if key in done and not want_probe:
                    continue
                res, model = train_one(
                    task_data=task_data,
                    arm=arm,
                    n=n,
                    d_model=args.d_model,
                    layers=args.layers,
                    attn_heads=args.attn_heads,
                    supervise=args.supervise,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=lr,
                    wd=wd,
                    seed=seed,
                    device=args.device,
                    return_model=True,
                )
                if key not in done:
                    row = {"stage": "algebra-n", "num_ops": args.num_ops, **asdict(res)}
                    _append_jsonl(log_path, row)
                    rows.append(row)
                    done.add(key)
                if want_probe:
                    probe = probe_transformer_internals(
                        model, task_data.val.x, task_data.token_names, n=n, groups=task_data.token_groups
                    )
                    (out_dir / f"probe_{arm}_n{n}_s{seed}.json").write_text(json.dumps(probe, indent=2) + "\n")
                    probe_md_parts.append(
                        format_internal_probe_markdown(probe, title=f"Internal Probe: `{arm}` (`{args.task}`, n={n}, s={seed})")
                    )
                print(
                    f"[alg {args.task} n={n} s={seed} {arm:20s}] "
                    f"ffn_w={res.ffn_hidden_width:4d} val={res.best_val_acc:.3f} "
                    f"test_fin={res.test_final_acc:.3f} ({res.elapsed_sec:.1f}s)"
                )

    filt = [
        r for r in rows
        if r["stage"] == "algebra-n"
        and r["task"] == args.task
        and int(r["train_size"]) == args.train_size
        and int(r["seed"]) in seeds
        and int(r["n"]) in ns
    ]
    grid: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in filt:
        grid[(r["arm"], int(r["n"]))].append(r)

    n_hdr = " | ".join(f"Cl({n}, 0) (D={1<<n})" for n in ns)
    sep = " | ".join(["---:"] * len(ns))
    lines = [
        f"# Algebra Dimension Sweep: `{args.task}` (`N={args.train_size}`, `d_model={args.d_model}`, seeds `{seeds}`)",
        "",
        "## Test Final Accuracy (mean ± std over fresh seeds)",
        f"| Arm | {n_hdr} |",
        f"| :--- | {sep} |",
    ]
    for arm in arms:
        cols = [_fmt_mean_std([r["test_final_acc"] for r in grid[(arm, n)]]) for n in ns]
        lines.append(f"| `{arm}` | {' | '.join(cols)} |")

    lines += [
        "",
        "## Mean Runtime (s)",
        f"| Arm | {n_hdr} |",
        f"| :--- | {sep} |",
    ]
    for arm in arms:
        cols = [
            f"{statistics.mean(r['elapsed_sec'] for r in grid[(arm, n)]):.1f}s" if grid[(arm, n)] else "—"
            for n in ns
        ]
        lines.append(f"| `{arm}` | {' | '.join(cols)} |")

    report = "\n".join(lines) + "\n"
    (out_dir / "algebra_n_report.md").write_text(report)
    if probe_md_parts:
        (out_dir / "sandwich_and_probes.md").write_text("\n".join(probe_md_parts) + "\n")
    print("\n" + report)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--task", choices=TASKS, default="oh_pose")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--num-ops", type=int, default=4)
    p.add_argument("--ood-ops", type=int, default=6)
    p.add_argument("--supervise", choices=("all", "final"), default="all")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", type=Path, required=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 multi-seed Clifford Transformer sweep runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tune = sub.add_parser("tune", help="Val-only (lr, wd) grid search on seed 0")
    _add_common(p_tune)
    p_tune.add_argument("--n", type=int, default=3)
    p_tune.add_argument("--train-size", type=int, default=3000)
    p_tune.add_argument("--lrs", default="1e-3,3e-3,1e-2")
    p_tune.add_argument("--wds", default="0.1,0.5")
    p_tune.add_argument("--seed", type=int, default=0)
    p_tune.set_defaults(func=cmd_tune)

    p_eff = sub.add_parser("sample-eff", help="Multi-seed sample-efficiency sweep")
    _add_common(p_eff)
    p_eff.add_argument("--n", type=int, default=3)
    p_eff.add_argument("--train-sizes", default="1000,2000,3000,5000")
    p_eff.add_argument("--seeds", default="1,2,3")
    p_eff.add_argument("--from-tune", type=Path, default=None)
    p_eff.add_argument("--lr", type=float, default=3e-3)
    p_eff.add_argument("--wd", type=float, default=0.2)
    p_eff.set_defaults(func=cmd_sample_eff)

    p_alg = sub.add_parser("algebra-n", help="Multi-seed Cl(n, 0) sweep across n in {2, 3, 4}")
    _add_common(p_alg)
    p_alg.add_argument("--ns", default="2,3,4")
    p_alg.add_argument("--train-size", type=int, default=3000)
    p_alg.add_argument("--seeds", default="1,2,3")
    p_alg.add_argument("--from-tune", type=Path, default=None)
    p_alg.add_argument("--lr", type=float, default=3e-3)
    p_alg.add_argument("--wd", type=float, default=0.2)
    p_alg.add_argument("--probe-seed", type=int, default=1)
    p_alg.set_defaults(func=cmd_algebra_n)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
