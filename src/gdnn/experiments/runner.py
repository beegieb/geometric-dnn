"""Backend-agnostic, multi-worker experiment runner for local GPUs and Google Colab.

Decouples Experiment 1 and Experiment 1b orchestration from any specific cloud vendor and runs
multiple independent training configs concurrently on a single GPU to saturate CUDA SMs.

Examples:
    uv run python -m gdnn.experiments.runner probe --arms relu,square,gsquare --workers-list 1,4,8
    uv run python -m gdnn.experiments.runner exp1 --name modadd --arms relu,square,gsquare --workers 8
    uv run python -m gdnn.experiments.runner fraction --arms square,relu,gsquare,scrambled --tasks modadd,s5 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
import os
import shutil
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

from ..algebra import pick_device
from . import batched, fraction, modadd, modadd_report


def default_workers(device: str) -> int:
    """Default concurrent training processes per device.

    Caps CUDA workers to available CPU cores (max 4) to avoid oversubscribing small VMs like
    2-vCPU Colab T4 runtimes while still overlapping Python/kernel-launch overhead.
    """
    if device.startswith("cuda"):
        return max(1, min(4, os.cpu_count() or 2))
    return 1


def _run_one(
    cfg_dict: dict,
    device: str,
    save_path: str | None,
    compile_model: bool,
) -> tuple[dict, str | None]:
    """Top-level picklable worker entry point for spawn-based ProcessPoolExecutor."""
    cfg = modadd.Config(**cfg_dict)
    target = Path(save_path) if save_path is not None else None
    tmp_path = target.with_suffix(".pt.tmp") if target is not None else None
    row = modadd.run(cfg, device, save_to=tmp_path, compile_model=compile_model)
    if tmp_path is not None and target is not None:
        tmp_path.replace(target)
    return row, save_path


def checkpoint_path(save_dir: Path, cfg: modadd.Config, multi_task: bool = False) -> Path:
    if multi_task:
        return save_dir / f"{cfg.task}-{cfg.arm}-f{cfg.train_fraction:g}-seed{cfg.seed}.pt"
    return save_dir / f"{cfg.arm}-seed{cfg.seed}.pt"


def sync_tree(src: Path, dst: Path) -> None:
    """Mirror files from ``src`` into ``dst`` (e.g. Google Drive) atomically where possible."""
    if src.resolve() == dst.resolve():
        return
    for item in src.rglob("*"):
        if not item.is_file() or item.suffix == ".tmp":
            continue
        rel = item.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size == item.stat().st_size and target.stat().st_mtime >= item.stat().st_mtime:
            continue
        tmp = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(item, tmp)
        tmp.replace(target)


def run_stage(
    configs: list[modadd.Config],
    path: Path | Callable[[str], Path],
    device: str,
    workers: int = 1,
    save_dir: Path | None = None,
    compile_model: bool = False,
    retries: int = 1,
    batch_models: int | None = None,
) -> int:
    """Run every config not yet recorded (or missing its checkpoint), returning count executed.

    When ``batch_models`` is > 1 (or None on CUDA), homogeneous configs are packed into vectorized
    in-process ensembles via ``batched.run_batch`` to saturate GPU SMs without process overhead.
    """
    if not configs:
        return 0
    path_of = path if callable(path) else (lambda _task: path)
    paths = sorted({path_of(cfg.task) for cfg in configs})
    for folder in {p.parent for p in paths} | ({save_dir} if save_dir is not None else set()):
        folder.mkdir(parents=True, exist_ok=True)
    multi_task = len({cfg.task for cfg in configs}) > 1 or len({cfg.train_fraction for cfg in configs}) > 1
    label = ", ".join(f"{p.parent.name}/{p.name}" for p in paths)
    use_batching = (batch_models is None and device.startswith("cuda")) or (batch_models is not None and batch_models > 1)

    def load_done() -> set[str]:
        return {modadd.config_of(row).key() for p in paths for row in modadd.load(p)}

    def pending(done: set[str]) -> list[tuple[modadd.Config, Path | None]]:
        items = []
        for cfg in configs:
            save_to = checkpoint_path(save_dir, cfg, multi_task=multi_task) if save_dir is not None else None
            if cfg.key() in done and (save_to is None or save_to.exists()):
                continue
            items.append((cfg, save_to))
        return items

    executed = 0
    for attempt in range(retries + 1):
        done = load_done()
        todo = pending(done)
        mode = f"batched(max={batch_models or 'auto'})" if use_batching else f"workers={workers}"
        print(
            f"{label}: {len(todo)} runs to do, {len(configs) - len(todo)} done "
            f"(device={device}, {mode}, compile={compile_model}, attempt={attempt + 1})",
            flush=True,
        )
        if not todo:
            return executed

        failed = 0
        if use_batching:
            groups: dict[tuple, list[tuple[modadd.Config, Path | None]]] = defaultdict(list)
            unbatchable: list[tuple[modadd.Config, Path | None]] = []
            for cfg, save_to in todo:
                if batched.is_batchable(cfg.arm):
                    key = (cfg.task, cfg.train_fraction, cfg.arm, cfg.generators, cfg.embed_std, cfg.steps)
                    groups[key].append((cfg, save_to))
                else:
                    unbatchable.append((cfg, save_to))

            for key, items in groups.items():
                arm, generators = key[2], key[3]
                items.sort(key=lambda item: (item[0].seed, item[0].lr, item[0].wd))
                chunk_size = batch_models if batch_models is not None else batched.recommended_batch_size(arm, generators, device)
                for i in range(0, len(items), chunk_size):
                    chunk = items[i : i + chunk_size]
                    chunk_cfgs = [c for c, _ in chunk]
                    chunk_saves = [s for _, s in chunk]
                    try:
                        rows = batched.run_batch(
                            chunk_cfgs,
                            device,
                            save_paths=chunk_saves,
                            on_complete=lambda cfg, row: _record_row(row, cfg, done, path_of),
                            compile_model=compile_model,
                        )
                        executed += len(rows)
                    except Exception as exc:
                        failed += len(chunk)
                        print(f"  batch failed {arm} ({len(chunk)} runs): {exc!r}"[:300], flush=True)
            todo = unbatchable
            if not todo:
                if not failed:
                    return executed
                continue

        if workers <= 1:
            for cfg, save_to in todo:
                try:
                    row, _ = _run_one(asdict(cfg), device, str(save_to) if save_to else None, compile_model)
                except Exception as exc:
                    failed += 1
                    print(f"  failed {cfg.arm} seed={cfg.seed}: {exc!r}"[:300], flush=True)
                    continue
                executed += 1
                _record_row(row, cfg, done, path_of)
        else:
            ctx = mp.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                futures = {
                    pool.submit(
                        _run_one,
                        asdict(cfg),
                        device,
                        str(save_to) if save_to else None,
                        compile_model,
                    ): cfg
                    for cfg, save_to in todo
                }
                for fut in concurrent.futures.as_completed(futures):
                    cfg = futures[fut]
                    try:
                        row, _ = fut.result()
                    except Exception as exc:
                        failed += 1
                        print(f"  failed {cfg.arm} seed={cfg.seed}: {exc!r}"[:300], flush=True)
                        continue
                    executed += 1
                    _record_row(row, cfg, done, path_of)
        if not failed:
            return executed

    remaining = len(pending(load_done()))
    if remaining:
        raise SystemExit(f"{remaining} runs for {label} failed after {retries + 1} attempts; re-run to resume")
    return executed


def _record_row(
    row: dict,
    cfg: modadd.Config,
    done: set[str],
    path_of: Callable[[str], Path],
) -> None:
    if cfg.key() not in done:
        with path_of(row["task"]).open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
        done.add(cfg.key())
    print(
        f"  {row['task']:<8} {row['arm']:<22} f={row['train_fraction']:<6g} lr={row['lr']:<6g} wd={row['wd']:<4g} "
        f"seed={row['seed']} to99(val)={row['to_99_val']} to99(test)={row['to_99_test']} "
        f"test={row['test_acc']:.4f} steps={row['steps_run']} {row['seconds']}s",
        flush=True,
    )


def probe(
    arms: list[str],
    generators: int = 8,
    steps: int = 300,
    device: str | None = None,
    workers_list: list[int] | None = None,
    batch_list: list[int] | None = None,
    compile_model: bool = False,
) -> dict[str, float]:
    """Measure single-run ms/step, optional multi-worker scaling, and batched ensemble scaling."""
    device = device or pick_device()
    out: dict[str, float] = {}
    print(f"Probing device={device} generators={generators} steps={steps} compile={compile_model}", flush=True)
    for arm in arms:
        cfg = modadd.Config(arm, 1e-3, 1.0, 0, steps=steps, generators=generators)
        modadd.run(replace(cfg, steps=50), device, compile_model=compile_model)
        ms = 1000.0 * modadd.run(cfg, device, compile_model=compile_model)["seconds"] / steps
        out[arm] = ms
        print(f"  {arm:<22} {ms:7.2f} ms/step", flush=True)

    if batch_list:
        print("\nIn-process batched ensemble scaling:", flush=True)
        for arm in arms:
            if not batched.is_batchable(arm):
                continue
            for m in batch_list:
                warm = [modadd.Config(arm, 1e-3, 1.0, s, steps=50, generators=generators) for s in range(m)]
                cfgs = [modadd.Config(arm, 1e-3, 1.0, s, steps=steps, generators=generators) for s in range(m)]
                batched.run_batch(warm, device, compile_model=compile_model)
                start = time.perf_counter()
                batched.run_batch(cfgs, device, compile_model=compile_model)
                elapsed = time.perf_counter() - start
                print(
                    f"  {arm:<14} batch={m:<2} {m} runs x {steps} steps in {elapsed:5.2f}s "
                    f"({elapsed / m:5.2f}s/run effective, {m * steps / elapsed:8.0f} steps/s aggregate)",
                    flush=True,
                )

    if workers_list:
        probe_arm = arms[0]
        print(f"\nSteady-state multi-worker scaling on arm={probe_arm!r} (excluding process spawn):", flush=True)
        for w in workers_list:
            warmup_cfgs = [modadd.Config(probe_arm, 1e-3, 1.0, seed, steps=50, generators=generators) for seed in range(w)]
            cfgs = [modadd.Config(probe_arm, 1e-3, 1.0, seed, steps=steps, generators=generators) for seed in range(w)]
            if w <= 1:
                modadd.run(warmup_cfgs[0], device, compile_model=compile_model)
                start = time.perf_counter()
                modadd.run(cfgs[0], device, compile_model=compile_model)
                elapsed = time.perf_counter() - start
            else:
                ctx = mp.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(max_workers=w, mp_context=ctx) as pool:
                    list(pool.map(_run_one, [asdict(c) for c in warmup_cfgs], [device] * w, [None] * w, [compile_model] * w))
                    start = time.perf_counter()
                    list(pool.map(_run_one, [asdict(c) for c in cfgs], [device] * w, [None] * w, [compile_model] * w))
                    elapsed = time.perf_counter() - start
            print(
                f"  workers={w:<2} {w} runs x {steps} steps in {elapsed:5.2f}s "
                f"({elapsed / w:5.2f}s/run effective, {w * steps / elapsed:7.0f} steps/s aggregate)",
                flush=True,
            )
    return out


def run_experiment1(
    out: Path,
    arms: list[str],
    generators: int = 8,
    steps: int = 10000,
    lrs: list[float] | None = None,
    wds: list[float] | None = None,
    task: str = "modadd",
    train_fraction: float = 0.3,
    device: str | None = None,
    workers: int | None = None,
    compile_model: bool = False,
    sync_dir: Path | None = None,
    batch_models: int | None = None,
) -> None:
    """Run Experiment 1's three selection stages and write report.md."""
    device = device or pick_device()
    workers = workers if workers is not None else default_workers(device)
    lrs = lrs or [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    wds = wds or [0.1, 0.3, 1.0, 3.0, 10.0]
    shared = dict(steps=steps, generators=generators, task=task, train_fraction=train_fraction)

    def best(path: Path, top: int, seeds) -> list[modadd.Config]:
        rows = [
            row
            for row in modadd.load(path)
            if row["arm"] in arms and all(getattr(modadd.config_of(row), k) == v for k, v in shared.items())
        ]
        return [
            modadd.Config(arm, lr, wd, seed, **shared)
            for arm, settings in modadd.ranked_settings(rows).items()
            for lr, wd in settings[:top]
            for seed in seeds
        ]

    grid = [modadd.Config(arm, lr, wd, 0, **shared) for arm in arms for lr in lrs for wd in wds]
    run_stage(grid, out / "tune.jsonl", device, workers=workers, compile_model=compile_model, batch_models=batch_models)
    if sync_dir:
        sync_tree(out, sync_dir)

    run_stage(
        best(out / "tune.jsonl", 3, (1, 2, 3)),
        out / "stage2.jsonl",
        device,
        workers=workers,
        compile_model=compile_model,
        batch_models=batch_models,
    )
    if sync_dir:
        sync_tree(out, sync_dir)

    run_stage(
        best(out / "stage2.jsonl", 1, range(4, 11)),
        out / "final.jsonl",
        device,
        workers=workers,
        save_dir=out / "models",
        compile_model=compile_model,
        batch_models=batch_models,
    )
    report_text = modadd_report.render_report(modadd.load(out / "final.jsonl"), out / "models")
    (out / "report.md").write_text(report_text + "\n")
    if sync_dir:
        sync_tree(out, sync_dir)


def run_fraction_sweep(
    results: Path,
    arms: list[str],
    tasks: list[str],
    steps: int = 10000,
    generators: int = 8,
    device: str | None = None,
    workers: int | None = None,
    budget_hours: float = 8.0,
    compile_model: bool = False,
    sync_dir: Path | None = None,
    batch_models: int | None = None,
) -> None:
    """Experiment 1b across tasks, one training fraction step down at a time, with wall-clock budgeting."""
    device = device or pick_device()
    workers = workers if workers is not None else default_workers(device)
    active = {task: list(arms) for task in tasks}
    start_wall = time.perf_counter()

    for i in range(max(len(fraction.FRACTIONS[task]) for task in active)):
        for task, names in active.items():
            fractions = fraction.FRACTIONS[task]
            if i >= len(fractions):
                active[task] = []
            elif i:
                rows = modadd.load(results / task / "select.jsonl")
                active[task] = [arm for arm in names if fraction.any_held(rows, arm, fractions[i - 1])]
        step = {task: fraction.FRACTIONS[task][i] for task, names in active.items() if names}
        if not step:
            break

        elapsed_hours = (time.perf_counter() - start_wall) / 3600.0
        print(f"{elapsed_hours:.2f} wall-clock hours elapsed (budget={budget_hours:g}h)", flush=True)
        if elapsed_hours >= budget_hours:
            raise SystemExit(f"stopping before {step}: wall-clock budget of {budget_hours:g}h reached")

        for task, part in step.items():
            print(f"{task} at training fraction {part:g}: {', '.join(active[task])}", flush=True)

        select_cfgs = [
            cfg
            for task, part in step.items()
            for arm in active[task]
            for cfg in fraction.selection_configs(task, arm, part, steps=steps, generators=generators)
        ]
        run_stage(
            select_cfgs,
            lambda task: results / task / "select.jsonl",
            device,
            workers=workers,
            compile_model=compile_model,
            batch_models=batch_models,
        )

        fresh: list[modadd.Config] = []
        for task, part in step.items():
            rows = modadd.load(results / task / "select.jsonl")
            matching = [
                r
                for r in rows
                if r["arm"] in active[task]
                and r["train_fraction"] == part
                and r.get("generators", 8) == generators
                and r.get("steps", 10000) == steps
            ]
            fresh += fraction.final_configs(matching)
        run_stage(
            fresh,
            lambda task: results / task / "final.jsonl",
            device,
            workers=workers,
            compile_model=compile_model,
            batch_models=batch_models,
        )

        for task in step:
            (results / task / "report.md").write_text(fraction.report(modadd.load(results / task / "final.jsonl")) + "\n")
        finished = {task: rows for task in modadd.TASKS if (rows := modadd.load(results / task / "final.jsonl"))}
        if finished:
            (results / "summary.md").write_text(fraction.summary(finished) + "\n")
        if sync_dir:
            sync_tree(results, sync_dir)

    print(f"Finished in {(time.perf_counter() - start_wall) / 3600.0:.2f} wall-clock hours", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="benchmark single-run ms/step, multi-worker, and batched scaling")
    p_probe.add_argument("--arms", default="relu,square,gsquare,scrambled")
    p_probe.add_argument("--generators", type=int, default=8)
    p_probe.add_argument("--steps", type=int, default=300)
    p_probe.add_argument("--workers-list", help="comma-separated worker counts to benchmark, e.g. 1,2,4")
    p_probe.add_argument("--batch-list", help="comma-separated batched ensemble sizes to benchmark, e.g. 1,8,25")
    p_probe.add_argument("--device", default=pick_device())
    p_probe.add_argument("--compile", action="store_true")

    p_exp1 = sub.add_parser("exp1", help="run all three stages of Experiment 1 and write report.md")
    p_exp1.add_argument("--name", required=True, help="folder under --results-dir")
    p_exp1.add_argument("--results-dir", type=Path, default=Path("results"))
    p_exp1.add_argument("--arms", required=True)
    p_exp1.add_argument("--generators", type=int, default=8)
    p_exp1.add_argument("--steps", type=int, default=10000)
    p_exp1.add_argument("--lrs", default="3e-3,1e-2,3e-2,1e-1,3e-1")
    p_exp1.add_argument("--wds", default="0.1,0.3,1,3,10")
    p_exp1.add_argument("--task", default="modadd", choices=modadd.TASKS)
    p_exp1.add_argument("--train-fraction", type=float, default=0.3)
    p_exp1.add_argument("--device", default=pick_device())
    p_exp1.add_argument("--workers", type=int, default=None)
    p_exp1.add_argument("--batch-models", type=int, default=None, help="models per GPU batch (default: auto on CUDA, 1 to disable)")
    p_exp1.add_argument("--compile", action="store_true")
    p_exp1.add_argument("--sync-dir", type=Path, help="mirror outputs here after each stage (e.g. Drive path)")

    p_frac = sub.add_parser("fraction", help="run Experiment 1b across tasks, one fraction step down at a time")
    p_frac.add_argument("--results-dir", type=Path, default=Path("results/fraction"))
    p_frac.add_argument("--arms", required=True)
    p_frac.add_argument("--tasks", default="modadd,s5")
    p_frac.add_argument("--generators", type=int, default=8)
    p_frac.add_argument("--steps", type=int, default=10000)
    p_frac.add_argument("--budget-hours", type=float, default=8.0, help="wall-clock cap in hours")
    p_frac.add_argument("--device", default=pick_device())
    p_frac.add_argument("--workers", type=int, default=None)
    p_frac.add_argument("--batch-models", type=int, default=None, help="models per GPU batch (default: auto on CUDA, 1 to disable)")
    p_frac.add_argument("--compile", action="store_true")
    p_frac.add_argument("--sync-dir", type=Path, help="mirror outputs here after each fraction (e.g. Drive path)")

    args = parser.parse_args()
    if args.command == "probe":
        workers_list = [int(w) for w in args.workers_list.split(",")] if args.workers_list else None
        batch_list = [int(m) for m in args.batch_list.split(",")] if args.batch_list else None
        probe(
            args.arms.split(","),
            generators=args.generators,
            steps=args.steps,
            device=args.device,
            workers_list=workers_list,
            batch_list=batch_list,
            compile_model=args.compile,
        )
    elif args.command == "exp1":
        run_experiment1(
            out=args.results_dir / args.name,
            arms=args.arms.split(","),
            generators=args.generators,
            steps=args.steps,
            lrs=[float(x) for x in args.lrs.split(",")],
            wds=[float(x) for x in args.wds.split(",")],
            task=args.task,
            train_fraction=args.train_fraction,
            device=args.device,
            workers=args.workers,
            compile_model=args.compile,
            sync_dir=args.sync_dir,
            batch_models=args.batch_models,
        )
    else:
        run_fraction_sweep(
            results=args.results_dir,
            arms=args.arms.split(","),
            tasks=args.tasks.split(","),
            steps=args.steps,
            generators=args.generators,
            device=args.device,
            workers=args.workers,
            budget_hours=args.budget_hours,
            compile_model=args.compile,
            sync_dir=args.sync_dir,
            batch_models=args.batch_models,
        )


if __name__ == "__main__":
    main()
