"""Experiment 1b: the smallest training set each hidden block still generalises from.

At experiment 1's usual training fraction the cheap product arms all generalise within a few
evaluations of each other, too close to rank. Here the training fraction shrinks instead, and the
question is where each arm stops holding 99% test accuracy. Every (arm, fraction) pair gets its
own setting: the listed lr:wd pairs run on the selection seeds, the best of them by validation
accuracy (``modadd.ranked_settings``) runs on fresh seeds, and only the fresh seeds are reported.

    uv run python -m gdnn.experiments.fraction select --task modadd --arms gsquare,graded-1-grade --out results/fraction/modadd
    uv run python -m gdnn.experiments.fraction final --out results/fraction/modadd
    uv run python -m gdnn.experiments.fraction report --out results/fraction/modadd
    uv run python -m gdnn.experiments.fraction summary --out results/fraction

The fractions, settings and seeds default to the constants below; ``select`` also takes
``--fractions 0.2,0.15`` and ``--settings 0.3:1,0.1:3`` (lr:wd pairs). It can be called again with
other arms; it adds to the same directory. It
works down from the largest fraction and stops an arm at the first fraction where none of its
selection runs holds 99% validation accuracy: smaller fractions are assumed to fail too and are
left out (a dash in the report).
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from . import modadd

# Symmetric hyperparameter grid shared across every arm so no arm hits boundary clipping or
# gets a different number of validation selection trials.
WHOLE_RANGE = (0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.175, 0.15, 0.125, 0.1, 0.075)
FRACTIONS = {
    "modadd": (0.3, 0.25, 0.2, 0.175, 0.15, 0.125, 0.1, 0.075),
    "s5": (0.4, 0.35, 0.3, 0.25, 0.2, 0.175, 0.15, 0.125),
    **{name: WHOLE_RANGE for name in ("z11xz11", "d60", "f110", "z37k3", "z29k4", "z19k6")},
}
SETTINGS = [(lr, wd) for lr in (0.003, 0.01, 0.03, 0.1, 0.3) for wd in (0.1, 0.3, 1.0, 3.0, 10.0)]
SELECTION_SEEDS, FRESH_SEEDS = (1, 2, 3), (4, 5, 6, 7, 8, 9, 10)


def settings_for(arm: str) -> list[tuple[float, float]]:
    """The symmetric (lr, wd) grid evaluated for every arm."""
    return list(SETTINGS)


def selection_configs(
    task: str,
    arm: str,
    fraction: float,
    seeds=SELECTION_SEEDS,
    steps: int = 10000,
    generators: int = 8,
    settings: list[tuple[float, float]] | None = None,
) -> list[modadd.Config]:
    return [
        modadd.Config(arm, lr, wd, seed, steps=steps, train_fraction=fraction, generators=generators, task=task)
        for lr, wd in (settings or settings_for(arm))
        for seed in seeds
    ]


def final_configs(rows: list[dict], seeds=FRESH_SEEDS) -> list[modadd.Config]:
    """Each (arm, fraction) in the selection rows at its selected setting, on the fresh seeds."""
    if not rows:
        return []
    templates: dict[tuple[str, float], modadd.Config] = {}
    for row in rows:
        key = (row["arm"], row["train_fraction"])
        templates.setdefault(key, modadd.config_of(row))
    return [
        replace(templates[arm, fraction], arm=arm, lr=lr, wd=wd, seed=seed, train_fraction=fraction)
        for (arm, fraction), (lr, wd) in selected(rows).items()
        for seed in seeds
    ]


def any_held(rows: list[dict], arm: str, fraction: float) -> bool:
    """Whether any run of ``arm`` at this training fraction held 99% validation accuracy."""
    return any(
        modadd.held_from(row, "val") is not None
        for row in rows
        if row["arm"] == arm and row["train_fraction"] == fraction
    )


def selected(rows: list[dict]) -> dict[tuple[str, float], tuple[float, float]]:
    """The best (lr, wd) for each (arm, training fraction), judged within that fraction only."""
    by_fraction = defaultdict(list)
    for row in rows:
        by_fraction[row["train_fraction"]].append(row)
    return {
        (arm, fraction): settings[0]
        for fraction, group in by_fraction.items()
        for arm, settings in modadd.ranked_settings(group).items()
    }


def held_counts(rows: list[dict]) -> dict[str, dict[float, tuple[int, int]]]:
    """Per arm and training fraction: how many runs held 99% test accuracy, and how many there were."""
    counts: dict[str, dict[float, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in rows:
        cell = counts[row["arm"]][row["train_fraction"]]
        cell[0] += modadd.held_from(row, "test") is not None
        cell[1] += 1
    return {arm: {fraction: tuple(cell) for fraction, cell in cells.items()} for arm, cells in counts.items()}


def holds_down_to(held: dict[float, tuple[int, int]], majority: bool = False) -> float | None:
    """The smallest fraction down to which every seed held, or with ``majority`` more than half of them.

    The count has to be met at every larger fraction as well.
    """
    lowest = None
    for fraction in sorted(held, reverse=True):
        count, total = held[fraction]
        if count < total and not (majority and 2 * count > total):
            break
        lowest = fraction
    return lowest


def summary(tasks: dict[str, list[dict]]) -> str:
    """One table over tasks: how small a training fraction each arm generalises from."""
    counts = {task: held_counts(rows) for task, rows in tasks.items()}
    arms = list(dict.fromkeys(arm for held in counts.values() for arm in held))
    lines = [
        "Smallest training fraction down to which most fresh seeds hold 99% test accuracy (in brackets: all of them).",
        "'>' marks an arm that did not manage it at the largest fraction tried.",
        "",
        "| arm | " + " | ".join(tasks) + " |",
        "|---|" + "---|" * len(tasks),
    ]

    def cell(held: dict[float, tuple[int, int]] | None) -> str:
        if not held:
            return "-"
        most, every = holds_down_to(held, majority=True), holds_down_to(held)
        return f"> {max(held):g}" if most is None else f"{most:g} ({'-' if every is None else format(every, 'g')})"

    for arm in arms:
        lines.append(f"| {arm} | " + " | ".join(cell(counts[task].get(arm)) for task in tasks) + " |")
    return "\n".join(lines)


def report(rows: list[dict]) -> str:
    cells = defaultdict(list)
    for row in rows:
        cells[row["arm"], row["train_fraction"]].append(row)
    arms = list(dict.fromkeys(row["arm"] for row in rows))
    fractions = sorted({row["train_fraction"] for row in rows}, reverse=True)
    header = "| arm | " + " | ".join(f"{f:g}" for f in fractions) + " |"
    rule = "|---|" + "---|" * len(fractions)

    def table(title: str, cell) -> str:
        lines = [f"## {title}", "", header, rule]
        for arm in arms:
            lines.append(f"| {arm} | " + " | ".join(cell(cells[arm, f]) if cells[arm, f] else "-" for f in fractions) + " |")
        return "\n".join(lines)

    def held_steps(runs: list[dict]) -> list[int]:
        return sorted(step for r in runs if (step := modadd.held_from(r, "test")) is not None)

    def held_cell(runs: list[dict]) -> str:
        steps = held_steps(runs)
        return f"{len(steps)}/{len(runs)}" + (f" ({statistics.median(steps):.0f})" if steps else "")

    lowest = ["## Smallest training fraction at which every seed held (and at all larger fractions)", ""]
    for arm, held in held_counts(rows).items():
        fraction = holds_down_to(held)
        lowest.append(f"- {arm}: {'none' if fraction is None else format(fraction, 'g')}")

    return "\n\n".join([
        "Fresh seeds only. A dash marks a fraction that was not run because no selection run held at the next larger one.",
        "\n".join(lowest),
        table("Seeds holding 99% test accuracy (median step from which they held), by training fraction", held_cell),
        table("Mean final test accuracy", lambda runs: f"{statistics.mean(r['test_acc'] for r in runs):.3f}"),
        table("Chosen lr, wd", lambda runs: f"{runs[0]['lr']:g}, {runs[0]['wd']:g}"),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="run every arm at every listed setting and fraction")
    select.add_argument("--task", required=True, choices=modadd.TASKS)
    select.add_argument("--arms", required=True)
    select.add_argument("--fractions", help="default: the task's entry in FRACTIONS")
    select.add_argument("--settings", help="comma-separated lr:wd pairs; default: settings_for(arm)")
    final = sub.add_parser("final", help="run each arm's selected setting at each fraction on fresh seeds")
    for p, default in ((select, SELECTION_SEEDS), (final, FRESH_SEEDS)):
        p.add_argument("--seeds", default=",".join(map(str, default)))
        p.add_argument("--device", default=modadd.pick_device())
        p.add_argument("--compile", action="store_true", help="wrap model with torch.compile")
    select.add_argument("--steps", type=int, default=10000)
    select.add_argument("--generators", type=int, default=8, help="8 for width 256, 10 for 1,024")
    sub.add_parser("report", help="print the tables for the fresh seeds")
    sub.add_parser("summary", help="one table over all tasks; --out is the directory holding the task directories")
    for p in sub.choices.values():
        p.add_argument("--out", type=Path, required=True, help="directory holding select.jsonl and final.jsonl")

    args = parser.parse_args()
    if args.command == "report":
        print(report(modadd.load(args.out / "final.jsonl")))
        return
    if args.command == "summary":
        found = {task: modadd.load(args.out / task / "final.jsonl") for task in modadd.TASKS}
        print(summary({task: rows for task, rows in found.items() if rows}))
        return
    seeds = [int(s) for s in args.seeds.split(",")]
    path = args.out / "select.jsonl"
    if args.command == "select":
        settings = args.settings and [tuple(float(x) for x in pair.split(":")) for pair in args.settings.split(",")]
        fractions = [float(f) for f in args.fractions.split(",")] if args.fractions else FRACTIONS[args.task]
        fractions = sorted(fractions, reverse=True)
        for arm in args.arms.split(","):
            for larger, fraction in zip([None, *fractions], fractions):
                if larger is not None and not any_held(modadd.load(path), arm, larger):
                    print(f"{arm}: nothing held at {larger:g}, leaving out {fraction:g} and below", flush=True)
                    break
                configs = selection_configs(
                    args.task,
                    arm,
                    fraction,
                    seeds=seeds,
                    steps=args.steps,
                    generators=args.generators,
                    settings=settings,
                )
                modadd.run_all(configs, path, args.device, compile_model=args.compile)
    else:
        modadd.run_all(
            final_configs(modadd.load(path), seeds),
            args.out / "final.jsonl",
            args.device,
            compile_model=args.compile,
        )


if __name__ == "__main__":
    main()
