"""Experiment 1: two-token group operations with interchangeable hidden blocks.

The tasks are modular addition, (a + b) mod 113 (the default), composition of permutations in S5,
which unlike addition does not commute, and six more groups of about the same size (see
``task``). Every model is ``logits = U block(E_a[a] + E_b[b])``. The hidden width is the dimension of
Cl(n, 0) for an n whose multivectors are exactly the real square matrices: 256 with 16 x 16
matrices (n = 8, the default) or 1,024 with 32 x 32 (n = 10). Only ``block`` differs between arms.

Arms without block parameters (the interaction itself is swapped):
    relu                coordinate ReLU
    square              coordinate square
    gsquare             h h, the geometric product of the hidden multivector with itself
    scrambled           the same product with a random sign on every structure constant of the
                        matrix product, which breaks associativity but keeps the sparsity
    xor-scrambled       as above, but the signs are scrambled in the blade (Cayley) table
    graded-R-PARTITION  mean of R geometric products (u_r * h)(v_r * h), each then weighted by o_r,
                        where u_r, v_r and o_r hold one learned weight per grade (PARTITION =
                        grade) or per group of a random partition of the blades into groups of the
                        same sizes (random). All weights start at 1, where this is gsquare.

Arms with a hidden linear map between two coordinate ReLUs:
    dense               free square matrix
    lowrank-R           rank R
    twosided-K-BASIS    sum of K terms a_k x b_k, where the coordinates the ReLU acts on are
                        blade coefficients (BASIS = blade), matrix entries (matrix), or a fixed
                        random rotation of them (random)

Settings are chosen in three stages so that no arm is judged on a lucky seed: a grid on seed 0,
each arm's three best settings again on seeds 1-3, and the best of those on fresh seeds. A run
counts as generalised only once it holds 99% accuracy for ten evaluations in a row (500 steps):
at high learning rates the arms with a trained block often touch 99% and then lose it again.

    uv run python -m gdnn.experiments.modadd grid --arms relu,gsquare --lrs 1e-2,1e-1 --wds 1,3 --out tune.jsonl
    uv run python -m gdnn.experiments.modadd rerun --from tune.jsonl --top 3 --seeds 1,2,3 --out stage2.jsonl
    uv run python -m gdnn.experiments.modadd rerun --from stage2.jsonl --seeds 4,5,6,7,8,9,10 --out final.jsonl --save-dir models
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..algebra import Algebra, pick_device
from ..blades import reorder_sign
from ..layers import TwoSided

P = 113
TASKS = ("modadd", "z11xz11", "d60", "z37k3", "z29k4", "z19k6", "s5", "f110")  # by largest irreducible representation
EVAL_EVERY = 50
TARGET = 0.99
HOLD = 10  # evaluations in a row at or above TARGET before a run counts as generalised
STOP_HOLD = HOLD + 4  # extra val-only buffer so a lagging test curve still gets HOLD evals


def dims(generators: int) -> tuple[int, int]:
    """Hidden width and matrix size for Cl(generators, 0)."""
    if generators % 8 not in (0, 2):
        raise ValueError("the blocks need Cl(n, 0) with n = 0 or 2 (mod 8), where multivectors are real matrices")
    return 1 << generators, 1 << (generators // 2)


def basis(name: str, generators: int, seed: int = 0) -> Tensor:
    """Orthogonal matrix whose row i is the flattened square matrix that coordinate i stands for."""
    width, size = dims(generators)
    if name == "matrix":
        return torch.eye(width)
    if name == "blade":
        kernel = Algebra(generators).matrix
        return kernel.to_matrix(torch.eye(width)).reshape(width, width) / math.sqrt(size)
    if name == "random":
        gen = torch.Generator().manual_seed(1234 + seed)
        q, r = torch.linalg.qr(torch.randn(width, width, generator=gen))
        return q * r.diagonal().sign()
    raise ValueError(name)


class MatrixCoordinates(nn.Module):
    """Reads hidden vectors as square matrices through a fixed orthogonal basis.

    Uses a zero-copy reshape for ``matrix``, an L2-cached dense orthogonal matmul for ``blade``
    at n <= 8 (where one GEMM beats multi-kernel launch overhead), ``MatrixKernel`` (O(8^(n/2)))
    for ``blade`` at n >= 10, and a dense orthogonal change of basis for ``random``.
    """

    def __init__(self, name: str, generators: int, seed: int = 0):
        super().__init__()
        if name not in ("blade", "matrix", "random"):
            raise ValueError(name)
        self.name = name
        self.size = dims(generators)[1]
        self._scale = math.sqrt(self.size)
        self._use_kernel = name == "blade" and generators > 8
        if self._use_kernel:
            self.kernel = Algebra(generators).matrix
        elif name == "blade":
            self.register_buffer("rows", basis("blade", generators), persistent=False)
        elif name == "random":
            self.register_buffer("rows", basis("random", generators, seed), persistent=True)

    def to_matrix(self, h: Tensor) -> Tensor:
        if self.name == "matrix":
            return h.unflatten(-1, (self.size, self.size))
        if self._use_kernel:
            return self.kernel.to_matrix(h).squeeze(-3) / self._scale
        return (h @ self.rows).unflatten(-1, (self.size, self.size))

    def from_matrix(self, m: Tensor) -> Tensor:
        if self.name == "matrix":
            return m.flatten(-2)
        if self._use_kernel:
            return self.kernel.from_matrix(m.unsqueeze(-3)) * self._scale
        return m.flatten(-2) @ self.rows.T


class Elementwise(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, h: Tensor) -> Tensor:
        return self.fn(h)


class GeometricSquare(nn.Module):
    """``h -> h h / size``: the geometric product, scaled to keep the coordinate scale of ``h**2``."""

    def __init__(self, generators: int):
        super().__init__()
        self.coords = MatrixCoordinates("blade", generators)

    def forward(self, h: Tensor) -> Tensor:
        x = self.coords.to_matrix(h)
        return self.coords.from_matrix(x @ x) / math.sqrt(self.coords.size)


class ScrambledSquare(nn.Module):
    """Matrix square with an independent random sign on each of its size**3 structure constants."""

    def __init__(self, generators: int, seed: int = 0):
        super().__init__()
        self.size = size = dims(generators)[1]
        gen = torch.Generator().manual_seed(4321 + seed)
        signs = torch.randint(0, 2, (size, size, size), generator=gen).float() * 2 - 1
        self.register_buffer("signs", signs, persistent=True)

    def forward(self, h: Tensor) -> Tensor:
        x = h.unflatten(-1, (self.size, self.size))
        return torch.einsum("bik,ijk,bkj->bij", x, self.signs, x).flatten(-2) / math.sqrt(self.size)


class XorSquare(nn.Module):
    """``out_k = sum_i s[k, i] h_{k^i} h_i / size`` in blade coordinates.

    With the Clifford signs this is ``GeometricSquare``; with all signs +1 it is the coordinate
    square in the Walsh-Hadamard basis; ``signs="random"`` scrambles them.
    """

    def __init__(self, signs: str, generators: int, seed: int = 0):
        super().__init__()
        self.width, self.size = width, _ = dims(generators)
        k = torch.arange(width)
        xor = k[:, None] ^ k[None, :]
        if signs == "clifford":
            table = torch.from_numpy(reorder_sign(xor.numpy(), k[None, :].numpy())).float()
        elif signs == "random":
            gen = torch.Generator().manual_seed(4321 + seed)
            table = torch.randint(0, 2, (width, width), generator=gen).float() * 2 - 1
        else:
            raise ValueError(signs)
        self.register_buffer("xor", xor.reshape(-1), persistent=False)
        self.register_buffer("signs", table, persistent=(signs == "random"))

    def forward(self, h: Tensor) -> Tensor:
        left = h.index_select(-1, self.xor).unflatten(-1, (self.width, self.width)) * self.signs
        return (left @ h.unsqueeze(-1)).squeeze(-1) / self.size


def partition(name: str, generators: int, seed: int = 0) -> Tensor:
    """The group each blade coefficient belongs to: its grade, or the grades dealt out at random."""
    grade = Algebra(generators).grade
    if name == "grade":
        return grade
    if name == "random":
        return grade[torch.randperm(len(grade), generator=torch.Generator().manual_seed(2468 + seed))]
    raise ValueError(name)


class GradedSquare(nn.Module):
    """``h -> mean_r o_r * ((u_r * h)(v_r * h)) / size``, with one weight per group of blades.

    Each weight is stored as its difference from 1, so weight decay pulls towards ``GeometricSquare``.
    """

    def __init__(self, terms: int, partition_name: str, generators: int, seed: int = 0):
        super().__init__()
        self.coords = MatrixCoordinates("blade", generators)
        self.register_buffer(
            "group", partition(partition_name, generators, seed), persistent=(partition_name == "random")
        )
        self.left, self.right, self.out = (nn.Parameter(torch.zeros(terms, generators + 1)) for _ in range(3))
        if terms > 1:  # identical terms would stay identical
            for weights in (self.left, self.right, self.out):
                nn.init.normal_(weights, std=0.1)

    def weights(self) -> tuple[Tensor, Tensor, Tensor]:
        """(terms, width) weights on each blade coefficient of the left factor, the right factor and the product."""
        return tuple(1 + w[:, self.group] for w in (self.left, self.right, self.out))

    def forward(self, h: Tensor) -> Tensor:
        left, right, out = self.weights()
        h = h.unsqueeze(-2)
        product = self.coords.to_matrix(h * left) @ self.coords.to_matrix(h * right)
        return (self.coords.from_matrix(product) * out).mean(-2) / math.sqrt(self.coords.size)


class Dense(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width, width) / math.sqrt(width))

    def forward(self, h: Tensor) -> Tensor:
        return h @ self.weight.T


class LowRank(nn.Module):
    def __init__(self, rank: int, width: int):
        super().__init__()
        std = (rank * width) ** -0.25
        self.down = nn.Parameter(torch.randn(width, rank) * std)
        self.up = nn.Parameter(torch.randn(rank, width) * std)

    def forward(self, h: Tensor) -> Tensor:
        return (h @ self.down) @ self.up


class TwoSidedIn(nn.Module):
    def __init__(self, terms: int, basis_name: str, generators: int, seed: int = 0):
        super().__init__()
        self.coords = MatrixCoordinates(basis_name, generators, seed)
        self.layer = TwoSided(self.coords.size, terms)

    def forward(self, h: Tensor) -> Tensor:
        return self.coords.from_matrix(self.layer(self.coords.to_matrix(h)))


class Hidden(nn.Module):
    """ReLU, a linear map, a bias, ReLU. The linear map is the part under test."""

    def __init__(self, linear: nn.Module, width: int):
        super().__init__()
        self.linear = linear
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, h: Tensor) -> Tensor:
        return F.relu(self.linear(F.relu(h)) + self.bias)


def make_block(arm: str, generators: int, seed: int = 0) -> nn.Module:
    width = dims(generators)[0]
    fixed = {
        "relu": lambda: Elementwise(F.relu),
        "square": lambda: Elementwise(torch.square),
        "gsquare": lambda: GeometricSquare(generators),
        "scrambled": lambda: ScrambledSquare(generators, seed),
        "xor-scrambled": lambda: XorSquare("random", generators, seed),
        "dense": lambda: Hidden(Dense(width), width),
    }
    if arm in fixed:
        return fixed[arm]()
    kind, *rest = arm.split("-")
    if kind == "lowrank":
        return Hidden(LowRank(int(rest[0]), width), width)
    if kind == "twosided":
        return Hidden(TwoSidedIn(int(rest[0]), rest[1], generators, seed), width)
    if kind == "graded":
        return GradedSquare(int(rest[0]), rest[1], generators, seed)
    raise ValueError(f"unknown arm {arm!r}")


@dataclass(frozen=True)
class Task:
    name: str
    table: Tensor  # table[a, b] is the answer token for the pair (a, b)

    @property
    def tokens(self) -> int:
        return self.table.shape[0]


def affine_table(p: int, k: int) -> Tensor:
    """The maps x -> a x + b mod p under composition, with a limited to the k residues whose k-th power is 1.

    Token p i + b is the map with a = g^i, for g the smallest residue of order k. For a prime p with
    k dividing p - 1 this group has p k elements and its largest irreducible representation is k x k.
    """
    g = next(g for g in range(1, p) if pow(g, k, p) == 1 and all(pow(g, j, p) != 1 for j in range(1, k)))
    i, b = torch.arange(p * k) // p, torch.arange(p * k) % p
    a = torch.tensor([pow(g, j, p) for j in range(k)])[i]
    # (a, b) after (c, d) is x -> a (c x + d) + b
    return p * ((i[:, None] + i[None, :]) % k) + (a[:, None] * b[None, :] + b[:, None]) % p


@functools.cache
def task(name: str) -> Task:
    """The multiplication table of a group, by name, with its largest irreducible representation.

    modadd   integers mod 113 under addition: commutative, cyclic (1 x 1)
    z11xz11  pairs of integers mod 11 under addition: commutative, not cyclic (121 elements, 1 x 1)
    d60      symmetries of a regular 60-gon: does not commute, but half of it is a cyclic group (120, 2 x 2)
    z37k3    maps x -> a x + b mod 37 with a^3 = 1, under composition (111, 3 x 3)
    z29k4    the same mod 29 with a^4 = 1 (116, 4 x 4)
    z19k6    the same mod 19 with a^6 = 1 (114, 6 x 6)
    s5       permutations of five points (120, 6 x 6)
    f110     all the maps x -> a x + b mod 11 with a != 0 (110, 10 x 10)
    """
    if name in ("z37k3", "z29k4", "z19k6"):
        p, k = (int(part) for part in name[1:].split("k"))
        return Task(name, affine_table(p, k))
    if name == "modadd":
        k = torch.arange(P)
        return Task(name, (k[:, None] + k[None, :]) % P)
    if name == "s5":  # tokens are the 120 permutations of five points; the answer is "a after b"
        perms = list(itertools.permutations(range(5)))
        index = {perm: i for i, perm in enumerate(perms)}
        return Task(name, torch.tensor([[index[tuple(a[i] for i in b)] for b in perms] for a in perms]))
    if name == "z11xz11":  # token 11 i + j is the pair (i, j)
        i, j = torch.arange(121) // 11, torch.arange(121) % 11
        return Task(name, 11 * ((i[:, None] + i[None, :]) % 11) + (j[:, None] + j[None, :]) % 11)
    if name == "d60":  # token i + 60 a is r^i s^a: a turn by i steps after a flip (a = 1) or no flip
        i, a = torch.arange(120) % 60, torch.arange(120) // 60
        turn = (i[:, None] + (1 - 2 * a[:, None]) * i[None, :]) % 60  # s r = r^-1 s
        return Task(name, turn + 60 * (a[:, None] ^ a[None, :]))
    if name == "f110":  # token 11 (a - 1) + b is the map x -> a x + b; the answer is "left map after right map"
        a, b = torch.arange(110) // 11 + 1, torch.arange(110) % 11
        scale = (a[:, None] * a[None, :]) % 11
        shift = (a[:, None] * b[None, :] + b[:, None]) % 11
        return Task(name, 11 * (scale - 1) + shift)
    raise ValueError(f"unknown task {name!r}")


class Net(nn.Module):
    def __init__(self, arm: str, embed_std: float, generators: int, tokens: int = P, seed: int = 0):
        super().__init__()
        width = dims(generators)[0]
        self.embed_a = nn.Embedding(tokens, width)
        self.embed_b = nn.Embedding(tokens, width)
        nn.init.normal_(self.embed_a.weight, std=embed_std)
        nn.init.normal_(self.embed_b.weight, std=embed_std)
        self.block = make_block(arm, generators, seed)
        self.unembed = nn.Linear(width, tokens, bias=False)

    def hidden(self, a: Tensor, b: Tensor) -> Tensor:
        return self.block(self.embed_a(a) + self.embed_b(b))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return self.unembed(self.hidden(a, b))


@dataclass(frozen=True)
class Config:
    arm: str
    lr: float
    wd: float
    seed: int
    steps: int = 20000
    train_fraction: float = 0.3
    embed_std: float = 1.0
    generators: int = 8
    task: str = "modadd"

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def split(
    train_fraction: float, task_name: str = "modadd", val_fraction: float = 0.1, seed: int = 0
) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """Train/val/test split of all pairs of tokens, seeded per run so seeds vary splits too."""
    if not (0.0 < train_fraction < 1.0) or not (0.0 < val_fraction < 1.0) or train_fraction + val_fraction >= 1.0:
        raise ValueError(
            f"train_fraction ({train_fraction}) and val_fraction ({val_fraction}) must be positive and sum to < 1"
        )
    table = task(task_name).table
    n = len(table)
    perm = torch.randperm(n * n, generator=torch.Generator().manual_seed(seed))
    a, b = perm // n, perm % n
    n_train, n_val = int(train_fraction * n * n), int(val_fraction * n * n)
    parts = {"train": slice(0, n_train), "val": slice(n_train, n_train + n_val), "test": slice(n_train + n_val, None)}
    return {name: (a[s], b[s], table[a[s], b[s]]) for name, s in parts.items()}


def run(cfg: Config, device: str, save_to: Path | None = None, compile_model: bool = False) -> dict:
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(cfg.seed)
    raw_model = Net(cfg.arm, cfg.embed_std, cfg.generators, task(cfg.task).tokens, seed=cfg.seed).to(device)
    model = torch.compile(raw_model) if compile_model else raw_model
    data = {
        name: tuple(t.to(device) for t in part)
        for name, part in split(cfg.train_fraction, cfg.task, seed=cfg.seed).items()
    }
    opt = torch.optim.AdamW(
        raw_model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.wd,
        betas=(0.9, 0.98),
        fused=device.startswith("cuda"),
    )

    reached: dict[str, int | None] = {"val": None, "test": None}
    acc = {name: 0.0 for name in data}
    curve, streak, step, loss = [], 0, 0, torch.tensor(float("nan"))
    a_train, b_train, y_train = data["train"]
    start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        train_logits = model(a_train, b_train)
        loss = F.cross_entropy(train_logits, y_train)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % EVAL_EVERY:
            continue
        if not torch.isfinite(loss):
            acc = {name: 0.0 for name in data}
            break
        with torch.no_grad():
            acc = {
                "train": (train_logits.detach().argmax(-1) == y_train).float().mean().item(),
                **{
                    name: (model(a, b).argmax(-1) == y).float().mean().item()
                    for name in ("val", "test")
                    for a, b, y in (data[name],)
                },
            }
        curve.append([step, round(loss.item(), 5), *(round(acc[name], 4) for name in ("train", "val", "test"))])
        for name in reached:
            if reached[name] is None and acc[name] >= TARGET:
                reached[name] = step
        # Stop using validation accuracy only (with a small post-HOLD buffer so test accuracy
        # crossing 99% slightly after val still gets a full HOLD window).
        streak = streak + 1 if acc["val"] >= TARGET else 0
        if streak >= STOP_HOLD:
            break

    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        torch.save(raw_model.state_dict(), save_to)
    block_params = sum(p.numel() for p in raw_model.block.parameters())
    final_loss = loss.item() if torch.isfinite(loss) else None
    return {
        **asdict(cfg),
        "block_params": block_params,
        "params": sum(p.numel() for p in raw_model.parameters()),
        "steps_run": step,
        "to_99_val": reached["val"],
        "to_99_test": reached["test"],
        "train_acc": acc["train"],
        "val_acc": acc["val"],
        "test_acc": acc["test"],
        "final_loss": final_loss,
        "seconds": round(time.perf_counter() - start, 1),
        "device": device,
        "curve": curve,
    }


def held_from(row: dict, part: str) -> int | None:
    """The step from which a run kept accuracy on ``part`` at or above TARGET for HOLD evaluations in a row.

    None if it never did, including when it reached the target and lost it again.
    """
    column = 2 + ("train", "val", "test").index(part)
    curve = row["curve"]
    streak = 0
    for idx, point in enumerate(curve):
        streak = streak + 1 if point[column] >= TARGET else 0
        if streak >= HOLD:
            return curve[idx - HOLD + 1][0]
    return None


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def config_of(row: dict) -> Config:
    """The config of a result row; rows written before a field existed get its default."""
    return Config(**{name: row[name] for name in Config.__dataclass_fields__ if name in row})


def run_all(
    configs: list[Config],
    out: Path,
    device: str,
    save_dir: Path | None = None,
    compile_model: bool = False,
) -> None:
    """Runs every config not already in ``out`` (or missing its checkpoint) and appends one JSON line per run."""
    done = {config_of(row).key() for row in load(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        save_to = save_dir / f"{cfg.arm}-seed{cfg.seed}.pt" if save_dir else None
        if cfg.key() in done and (save_to is None or save_to.exists()):
            continue
        row = run(cfg, device, save_to, compile_model=compile_model)
        if cfg.key() not in done:
            with out.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            done.add(cfg.key())
        print(
            f"{cfg.arm:<22} lr={cfg.lr:<7g} wd={cfg.wd:<5g} seed={cfg.seed} "
            f"to99(test)={row['to_99_test']} test={row['test_acc']:.4f} train={row['train_acc']:.4f} "
            f"steps={row['steps_run']} {row['seconds']}s",
            flush=True,
        )


def ranked_settings(rows: list[dict]) -> dict[str, list[tuple[float, float]]]:
    """Per arm, its (lr, wd) settings from best to worst, judged on validation accuracy only.

    Order: highest fraction of seeds holding 99% (see ``held_from``), then fewest median steps
    until they do, then highest mean final validation accuracy.
    """
    groups: dict[tuple[str, float, float], list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["arm"], row["lr"], row["wd"]].append(row)
    ranked: dict[str, list] = defaultdict(list)
    for (arm, lr, wd), runs in groups.items():
        steps = [held_from(r, "val") or math.inf for r in runs]
        hold_rate = sum(s < math.inf for s in steps) / len(runs)
        accuracy = statistics.mean(r["val_acc"] for r in runs)
        ranked[arm].append(((-hold_rate, statistics.median(steps), -accuracy), lr, wd))
    return {arm: [(lr, wd) for _, lr, wd in sorted(settings)] for arm, settings in ranked.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    grid = sub.add_parser("grid", help="run every combination of the listed settings")
    grid.add_argument("--arms", required=True)
    grid.add_argument("--lrs", required=True)
    grid.add_argument("--wds", required=True)
    grid.add_argument("--seeds", default="0")

    rerun = sub.add_parser("rerun", help="rerun each arm's best settings from an earlier stage on other seeds")
    rerun.add_argument("--from", dest="source", type=Path, required=True)
    rerun.add_argument("--top", type=int, default=1, help="how many settings per arm to carry over")
    rerun.add_argument("--seeds", required=True)
    rerun.add_argument("--save-dir", type=Path, help="save trained models; needs --top 1")

    for p in (grid, rerun):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--steps", type=int, default=Config.steps)
        p.add_argument("--train-fraction", type=float, default=Config.train_fraction)
        p.add_argument("--embed-std", type=float, default=Config.embed_std)
        p.add_argument("--generators", type=int, default=Config.generators, help="8 for width 256, 10 for 1,024")
        p.add_argument("--task", default=Config.task, choices=TASKS)
        p.add_argument("--device", default=pick_device())
        p.add_argument("--compile", action="store_true", help="wrap model with torch.compile")

    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    shared = dict(
        steps=args.steps,
        train_fraction=args.train_fraction,
        embed_std=args.embed_std,
        generators=args.generators,
        task=args.task,
    )
    if args.command == "grid":
        configs = [
            Config(arm, float(lr), float(wd), seed, **shared)
            for arm in args.arms.split(",")
            for lr in args.lrs.split(",")
            for wd in args.wds.split(",")
            for seed in seeds
        ]
        run_all(configs, args.out, args.device, compile_model=args.compile)
    else:
        if args.save_dir and args.top != 1:
            parser.error("--save-dir names files by arm and seed, so it needs --top 1")
        source_rows = [
            row
            for row in load(args.source)
            if all(getattr(config_of(row), k) == v for k, v in shared.items())
        ]
        configs = [
            Config(arm, lr, wd, seed, **shared)
            for arm, settings in ranked_settings(source_rows).items()
            for lr, wd in settings[: args.top]
            for seed in seeds
        ]
        run_all(configs, args.out, args.device, args.save_dir, compile_model=args.compile)


if __name__ == "__main__":
    main()
