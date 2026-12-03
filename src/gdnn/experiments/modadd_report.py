"""Summarise experiment 1: time to generalise, and what the trained networks learned.

    uv run python -m gdnn.experiments.modadd_report --final results/modadd/final.jsonl --models results/modadd/models
"""

from __future__ import annotations

import argparse
import itertools
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from torch import Tensor

from ..algebra import Algebra
from . import modadd
from .modadd import P


def frequency_shares(table: Tensor) -> Tensor:
    """Share of an embedding table's non-constant energy at each of the 56 token frequencies.

    The measure sums over hidden coordinates, so it does not depend on the hidden basis.
    """
    power = torch.fft.rfft(table, dim=0)[1:].abs().square().sum(-1)
    return power / power.sum()


def effective_count(shares: Tensor) -> float:
    """Participation ratio: 1 when one entry holds everything, len(shares) when all are equal."""
    return (1 / shares.square().sum()).item()


def linear_cka(x: Tensor, y: Tensor) -> float:
    x = x - x.mean(0)
    y = y - y.mean(0)
    return ((x.T @ y).square().sum() / ((x.T @ x).norm() * (y.T @ y).norm())).item()


# Characters of the irreducible representations of S5 on its classes, in the order of S5_CLASSES.
S5_CLASSES = [(1, 1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2), (4, 1), (5,)]
S5_IRREPS = {
    "trivial": (1, 1, 1, 1, 1, 1, 1),
    "sign": (1, -1, 1, 1, -1, -1, 1),
    "standard (dim 4)": (4, 2, 0, 1, -1, 0, -1),
    "standard x sign (4)": (4, -2, 0, 1, 1, 0, -1),
    "dim 5": (5, 1, 1, -1, 1, -1, 0),
    "dim 5 x sign": (5, -1, 1, -1, -1, 1, 0),
    "dim 6": (6, 0, -2, 0, 0, 0, 1),
}


def cycle_type(perm: tuple[int, ...]) -> tuple[int, ...]:
    lengths, seen = [], set()
    for start in perm:
        length = 0
        while start not in seen:
            seen.add(start)
            start, length = perm[start], length + 1
        if length:
            lengths.append(length)
    return tuple(sorted(lengths, reverse=True))


def s5_projectors() -> dict[str, Tensor]:
    """For each irreducible representation of S5, the projector onto the functions on S5 built from it.

    These seven spaces play the role that the token frequencies play for modular addition.
    """
    perms = list(itertools.permutations(range(5)))  # the token order of modadd.task("s5")
    table = modadd.task("s5").table
    inverse = (table == perms.index((0, 1, 2, 3, 4))).int().argmax(1)
    class_of = torch.tensor([S5_CLASSES.index(cycle_type(perm)) for perm in perms])
    quotient_class = class_of[table[:, inverse]]  # the class of x y^-1 for every pair of tokens
    return {
        name: chars[0] / len(perms) * torch.tensor(chars, dtype=torch.float64)[quotient_class]
        for name, chars in S5_IRREPS.items()
    }


def performance_table(rows: list[dict]) -> str:
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    lines = [
        "| arm | block params | lr | wd | step from which 99% test held: median (min-max) | seeds holding 99% "
        "| seeds touching 99% | mean final test acc |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, runs in by_arm.items():
        held = sorted(step for r in runs if (step := modadd.held_from(r, "test")) is not None)
        if len(held) == len(runs):
            steps = f"{statistics.median(held):.0f} ({held[0]}-{held[-1]})"
        elif held:
            steps = f"not all; best {held[0]}"
        else:
            steps = "never"
        touched = sum(r["to_99_test"] is not None for r in runs)
        accuracy = statistics.mean(r["test_acc"] for r in runs)
        lrs = {r["lr"] for r in runs}
        wds = {r["wd"] for r in runs}
        lr_s = f"{runs[0]['lr']:g}" if len(lrs) == 1 else "mixed"
        wd_s = f"{runs[0]['wd']:g}" if len(wds) == 1 else "mixed"
        lines.append(
            f"| {arm} | {runs[0]['block_params']} | {lr_s} | {wd_s} | {steps} "
            f"| {len(held)}/{len(runs)} | {touched}/{len(runs)} | {accuracy:.4f} |"
        )
    return "\n".join(lines)


def load_models(rows: list[dict], models: Path) -> tuple[dict[str, list[modadd.Net]], dict[str, str]]:
    """Networks that ended at 99% test accuracy or better, per arm, plus a note for arms where some did not.

    The saved weights are the final ones, so a run that touched 99% and then collapsed has nothing
    learned left to analyse.
    """
    out, totals = defaultdict(list), defaultdict(int)
    for row in rows:
        path = models / f"{row['arm']}-seed{row['seed']}.pt"
        if not path.exists():
            continue
        totals[row["arm"]] += 1
        if row["test_acc"] >= modadd.TARGET:
            tokens = modadd.task(row.get("task", "modadd")).tokens
            net = modadd.Net(
                row["arm"], row["embed_std"], row.get("generators", 8), tokens, seed=row["seed"]
            )
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            out[row["arm"]].append(net.eval())
    partial = {arm: f"{len(out[arm])} of {n}" for arm, n in totals.items() if len(out[arm]) < n}
    return {arm: nets for arm, nets in out.items() if nets}, partial


def embedding_table(nets: dict[str, list[modadd.Net]]) -> str:
    torch.manual_seed(0)
    width = next(iter(nets.values()))[0].embed_a.weight.shape[1]
    reference = frequency_shares(torch.randn(P, width))
    lines = [
        "| arm | effective number of frequencies (of 56) | energy in top 5 frequencies |",
        "|---|---|---|",
        f"| untrained reference | {effective_count(reference):.1f} | {reference.topk(5).values.sum().item():.2f} |",
    ]
    for arm, models in nets.items():
        counts, tops = [], []
        for net in models:
            for table in (net.embed_a.weight.detach(), net.embed_b.weight.detach()):
                shares = frequency_shares(table)
                counts.append(effective_count(shares))
                tops.append(shares.topk(5).values.sum().item())
        lines.append(f"| {arm} | {statistics.mean(counts):.1f} | {statistics.mean(tops):.2f} |")
    return "\n".join(lines)


def irrep_table(nets: dict[str, list[modadd.Net]]) -> str:
    """Share of each S5 embedding table's energy that lies in the space of each irreducible representation."""
    projectors = s5_projectors()

    def shares(table: Tensor) -> list[float]:
        table = table.double()
        return [((projector @ table).square().sum() / table.square().sum()).item() for projector in projectors.values()]

    torch.manual_seed(0)
    width = next(iter(nets.values()))[0].embed_a.weight.shape[1]
    lines = ["| arm | " + " | ".join(projectors) + " |", "|---" * (len(projectors) + 1) + "|"]
    lines.append("| untrained reference | " + " | ".join(f"{v:.2f}" for v in shares(torch.randn(120, width))) + " |")
    for arm, models in nets.items():
        rows = [shares(e.weight.detach()) for net in models for e in (net.embed_a, net.embed_b)]
        lines.append(f"| {arm} | " + " | ".join(f"{statistics.mean(column):.2f}" for column in zip(*rows)) + " |")
    return "\n".join(lines)


def graded_table(nets: dict[str, list[modadd.Net]]) -> str:
    """How far the learned group weights of the graded-square arms moved from 1, their starting value.

    At 1 the block is the plain geometric square. For the grade partition, group g is grade g.
    """
    graded = {arm: models for arm, models in nets.items() if arm.startswith("graded-")}
    if not graded:
        return ""
    groups = next(iter(graded.values()))[0].block.left.shape[1]
    lines = ["| arm | " + " | ".join(f"group {g}" for g in range(groups)) + " |", "|---" * (groups + 1) + "|"]
    for arm, models in graded.items():
        moved = torch.stack([
            torch.cat([net.block.left, net.block.right, net.block.out]).detach().abs().mean(0) for net in models
        ]).mean(0)
        lines.append(f"| {arm} | " + " | ".join(f"{v:.2f}" for v in moved.tolist()) + " |")
    return "\n".join(lines)


def cka_table(nets: dict[str, list[modadd.Net]]) -> str:
    """Mean linear CKA between block outputs on all pairs of tokens, three models per arm.

    The diagonal compares different seeds of the same arm.
    """
    tokens = next(iter(nets.values()))[0].embed_a.num_embeddings
    a, b = torch.arange(tokens).repeat_interleave(tokens), torch.arange(tokens).repeat(tokens)
    with torch.no_grad():
        hidden = {arm: [net.hidden(a, b) for net in models[:3]] for arm, models in nets.items()}
    arms = list(hidden)
    lines = ["| | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
    for first in arms:
        cells = []
        for second in arms:
            values = [
                linear_cka(x, y)
                for i, x in enumerate(hidden[first])
                for j, y in enumerate(hidden[second])
                if first != second or i < j
            ]
            cells.append(f"{statistics.mean(values):.2f}" if values else "-")
        lines.append(f"| {first} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def geometric_square_report(models: list[modadd.Net], generators: int, embed_std: float = 1.0) -> str:
    """How the geometric-square networks use the algebra: grades, and self versus cross products."""
    alg = Algebra(generators)
    coords = modadd.MatrixCoordinates("blade", generators)
    size = coords.size
    tokens = models[0].embed_a.num_embeddings

    def measure(nets: list[modadd.Net]) -> tuple[Tensor, float, float]:
        grade_share = torch.zeros(generators + 1)
        cross_share, rank = [], []
        for net in nets:
            ea, eb = net.embed_a.weight.detach(), net.embed_b.weight.detach()
            energy = ea.square().sum(0) + eb.square().sum(0)
            grade_share += torch.zeros(generators + 1).index_add(0, alg.grade, energy) / energy.sum() / len(nets)
            xa, xb = coords.to_matrix(ea), coords.to_matrix(eb)
            # The block computes (xa + xb)^2 = xa^2 + xb^2 + (xa xb + xb xa); only the last part mixes a and b.
            cross = (xa[:, None] @ xb[None] + xb[None] @ xa[:, None]).square().sum((-1, -2)).mean()
            own = (xa @ xa).square().sum((-1, -2)).mean() + (xb @ xb).square().sum((-1, -2)).mean()
            cross_share.append((cross / (cross + own)).item())
            energy_per_direction = torch.linalg.svdvals(torch.cat([xa, xb])).square()
            shares = energy_per_direction / energy_per_direction.sum(-1, keepdim=True)
            rank.append((1 / shares.square().sum(-1)).mean().item())
        return grade_share, statistics.mean(cross_share), statistics.mean(rank)

    torch.manual_seed(0)
    untrained = [modadd.Net("gsquare", embed_std, generators, tokens=tokens) for _ in models]
    (grades, cross, rank), (grades0, cross0, rank0) = measure(models), measure(untrained)
    header = "| | " + " | ".join(f"grade {g}" for g in range(generators + 1)) + " |"
    lines = [header, "|---" * (generators + 2) + "|"]
    lines.append("| embedding energy, trained | " + " | ".join(f"{v:.3f}" for v in grades.tolist()) + " |")
    lines.append("| embedding energy, untrained | " + " | ".join(f"{v:.3f}" for v in grades0.tolist()) + " |")
    lines.append("")
    lines.append("| | trained | untrained |\n|---|---|---|")
    lines.append(f"| share of block output energy from products mixing a and b | {cross:.2f} | {cross0:.2f} |")
    lines.append(f"| effective rank of a token as a {size}x{size} matrix ({size} for a rotor) | {rank:.1f} | {rank0:.1f} |")
    return "\n".join(lines)


def render_report(rows: list[dict], models: Path | None = None) -> str:
    """Build the full markdown report for Experiment 1."""
    if not rows:
        return "No runs recorded."
    sections = ["## Time to generalise\n\n" + performance_table(rows)]
    if models is None or not models.exists():
        return "\n\n".join(sections)
    nets, partial = load_models(rows, models)
    if not nets:
        return "\n\n".join(sections)
    if partial:
        note = ", ".join(f"{arm} ({count})" for arm, count in partial.items())
        sections.append(
            f"The tables below use only runs that ended at 99% test accuracy or better: {note}; all runs for the other arms."
        )
    task_name = rows[0].get("task", "modadd")
    if task_name == "s5":
        sections.append("## Share of embedding energy per irreducible representation of S5\n\n" + irrep_table(nets))
    elif task_name == "modadd":
        sections.append("## Frequency content of the learned embeddings\n\n" + embedding_table(nets))
    sections.append("## Similarity of block outputs (linear CKA)\n\n" + cka_table(nets))
    if "gsquare" in nets:
        sections.append(
            "## Geometric-square networks\n\n"
            + geometric_square_report(
                nets["gsquare"], rows[0].get("generators", 8), embed_std=rows[0].get("embed_std", 1.0)
            )
        )
    if any(arm.startswith("graded-") for arm in nets):
        sections.append(
            "## Graded-square networks: mean distance of the learned weights from 1\n\n" + graded_table(nets)
        )
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()

    print(render_report(modadd.load(args.final), args.models))


if __name__ == "__main__":
    main()
