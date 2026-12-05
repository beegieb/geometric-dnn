"""Phase 1: Multi-head Clifford FFN ablations on discrete-token sequence tasks.

Compares iso-parameter causal Transformers whose only varying component is the FFN block:
    dense-gelu            standard Linear -> GELU -> Linear
    dense-swiglu          standard Linear -> SiLU(u) * v -> Linear
    clifford-gradegate    CliffordLinear -> GradeNormGated -> CliffordLinear
    clifford-bladegelu    CliffordLinear -> coordinate GELU -> CliffordLinear
    clifford-lr-gradegate two-sided CliffordLinear (Lx + xR) -> GradeNormGated -> two-sided
    dense-geoglu          Linear -> head-wise CliffordProduct(u, v) -> Linear
    clifford-geoglu       CliffordLinear -> head-wise CliffordProduct(u, v) -> CliffordLinear
    scrambled-linear      ScrambledLinear -> GradeNormGated -> ScrambledLinear (matched control)
    scrambled-geoglu      Linear -> head-wise ScrambledProduct(u, v) -> Linear (matched control)

Tasks (all discrete token sequences with exact algebraic ground truth):
    oh_vector   [state_0, op_1, ..., op_L] -> final 3D signed axis (+x/-x/+y/-y/+z/-z).
                Vocab splits cleanly into 6 vector states, 6 3D rotations, and 4 reflections.
    oh_pose     [op_1, ..., op_L] -> net 3D cube symmetry element in O_h (48 classes).
    s5_seq      [g_1, ..., g_L] -> composed permutation in S_5 (120 classes, non-3D control).

Example usage:
    uv run python -m gdnn.experiments.seq_clifford --task oh_vector --arms dense-gelu,dense-swiglu,clifford-gradegate,clifford-geoglu,scrambled-linear --n 3 --train-size 2000 --steps 2000
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..algebra import pick_device
from ..layers import (
    CliffordAttention,
    CliffordLinear,
    CliffordProduct,
    CliffordSandwich,
    GradeNormGated,
    GradeRMSNorm,
    ScrambledLinear,
    ScrambledProduct,
)
from ..probes import (
    format_internal_probe_markdown,
    format_probe_markdown,
    probe_transformer_internals,
    summarize_token_embeddings,
)

ARMS = (
    "dense-gelu",
    "dense-swiglu",
    "clifford-gradegate",
    "clifford-bladegelu",
    "clifford-lr-gradegate",
    "dense-geoglu",
    "dense-geoglu-silu",
    "dense-sandwich",
    "clifford-geoglu",
    "scrambled-linear",
    "scrambled-bladegelu",
    "scrambled-geoglu",
)

TASKS = ("oh_vector", "oh_pose", "s5_seq")


# ---------------------------------------------------------------------------
# Discrete-token algebraic sequence tasks
# ---------------------------------------------------------------------------

def _oh_operators() -> tuple[list[str], list[np.ndarray], dict[str, list[int]]]:
    """10 named 3x3 integer orthogonal operators generating the 48-element octahedral group O_h."""
    ops: list[tuple[str, list[list[int]]]] = [
        # 6 quarter-turn proper rotations (det = +1)
        ("rot_x+", [[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        ("rot_x-", [[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
        ("rot_y+", [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
        ("rot_y-", [[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
        ("rot_z+", [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        ("rot_z-", [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
        # 3 coordinate-plane reflections + spatial inversion (det = -1)
        ("flip_x", [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("flip_y", [[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        ("flip_z", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
        ("invert", [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]),
    ]
    names = [name for name, _ in ops]
    mats = [np.array(m, dtype=np.int64) for _, m in ops]
    groups = {
        "rotations": list(range(0, 6)),
        "reflections": list(range(6, 10)),
    }
    return names, mats, groups


def _all_oh_elements() -> dict[tuple[int, ...], int]:
    """Enumerates all 48 signed 3x3 permutation matrices in O_h in deterministic order."""
    elems: list[tuple[int, ...]] = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1, 1), repeat=3):
            m = np.zeros((3, 3), dtype=np.int64)
            for r, (c, s) in enumerate(zip(perm, signs)):
                m[r, c] = s
            elems.append(tuple(int(v) for v in m.reshape(-1)))
    assert len(elems) == 48
    return {k: idx for idx, k in enumerate(elems)}


def _s5_generators() -> tuple[list[str], list[tuple[int, ...]], dict[tuple[int, ...], int]]:
    """10 named generators of S_5 (transpositions, 3-cycles, 5-cycles) + full 120-element index."""
    gens: list[tuple[str, tuple[int, ...]]] = [
        ("swap_01", (1, 0, 2, 3, 4)),
        ("swap_12", (0, 2, 1, 3, 4)),
        ("swap_23", (0, 1, 3, 2, 4)),
        ("swap_34", (0, 1, 2, 4, 3)),
        ("swap_04", (4, 1, 2, 3, 0)),
        ("cyc3_012", (1, 2, 0, 3, 4)),
        ("cyc3_234", (0, 1, 3, 4, 2)),
        ("cyc5+", (1, 2, 3, 4, 0)),
        ("cyc5-", (4, 0, 1, 2, 3)),
        ("double_swap", (1, 0, 3, 2, 4)),
    ]
    all_perms = list(itertools.permutations(range(5)))
    assert len(all_perms) == 120
    index = {p: i for i, p in enumerate(all_perms)}
    return [n for n, _ in gens], [p for _, p in gens], index


def _compose_perm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Composition a o b: apply b then a."""
    return tuple(a[i] for i in b)


@dataclass
class SequenceSplit:
    x: Tensor  # (N, seq_len) int64
    y: Tensor  # (N, num_ops) int64 — target state after each operator step 1..num_ops


@dataclass
class SequenceTaskData:
    name: str
    token_names: list[str]
    token_groups: dict[str, list[int]]
    vocab_size: int
    num_classes: int
    seq_len: int
    ood_seq_len: int
    has_prefix_state: bool
    train: SequenceSplit
    val: SequenceSplit
    test: SequenceSplit
    ood_test: SequenceSplit


def _sample_unique_sequences(
    rng: np.random.Generator,
    total: int,
    length: int,
    op_choices: int,
    prefix_choices: int | None = None,
) -> np.ndarray:
    """Samples ``total`` strictly distinct sequences to prevent train/val/test leakage."""
    seen: set[tuple[int, ...]] = set()
    rows: list[tuple[int, ...]] = []
    # Oversample in chunks for speed.
    while len(rows) < total:
        need = max((total - len(rows)) * 2, 256)
        ops = rng.integers(0, op_choices, size=(need, length))
        if prefix_choices is not None:
            pref = rng.integers(0, prefix_choices, size=(need, 1))
            batch = np.concatenate([pref, ops + prefix_choices], axis=1)
        else:
            batch = ops
        for row in batch:
            key = tuple(int(v) for v in row)
            if key not in seen:
                seen.add(key)
                rows.append(key)
                if len(rows) == total:
                    break
    return np.array(rows, dtype=np.int64)


def make_sequence_task(
    task: str,
    train_size: int = 2000,
    val_size: int = 512,
    test_size: int = 1024,
    num_ops: int = 4,
    ood_ops: int = 6,
    seed: int = 0,
) -> SequenceTaskData:
    """Builds disjoint train/val/test splits plus a longer-sequence OOD split."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")

    rng = np.random.default_rng(seed + 1337)
    total_id = train_size + val_size + test_size

    if task == "oh_vector":
        axis_names = ["+x", "-x", "+y", "-y", "+z", "-z"]
        axis_vecs = [
            np.array([1, 0, 0], dtype=np.int64),
            np.array([-1, 0, 0], dtype=np.int64),
            np.array([0, 1, 0], dtype=np.int64),
            np.array([0, -1, 0], dtype=np.int64),
            np.array([0, 0, 1], dtype=np.int64),
            np.array([0, 0, -1], dtype=np.int64),
        ]
        vec_to_cls = {tuple(int(c) for c in v): i for i, v in enumerate(axis_vecs)}
        op_names, op_mats, op_groups = _oh_operators()

        token_names = axis_names + op_names
        token_groups = {
            "states": list(range(6)),
            "rotations": [6 + i for i in op_groups["rotations"]],
            "reflections": [6 + i for i in op_groups["reflections"]],
        }
        num_classes = 6
        seq_len = 1 + num_ops
        ood_seq_len = 1 + ood_ops
        has_prefix_state = True

        def label_fn(seqs: np.ndarray) -> np.ndarray:
            steps_n = seqs.shape[1] - 1
            ys = np.empty((len(seqs), steps_n), dtype=np.int64)
            for idx, row in enumerate(seqs):
                v = axis_vecs[int(row[0])]
                for t, tok in enumerate(row[1:]):
                    v = op_mats[int(tok) - 6] @ v
                    ys[idx, t] = vec_to_cls[tuple(int(c) for c in v)]
            return ys

        id_seqs = _sample_unique_sequences(rng, total_id, num_ops, len(op_names), prefix_choices=6)
        ood_seqs = _sample_unique_sequences(rng, test_size, ood_ops, len(op_names), prefix_choices=6)

    elif task == "oh_pose":
        op_names, op_mats, op_groups = _oh_operators()
        oh_index = _all_oh_elements()
        token_names = op_names
        token_groups = op_groups
        num_classes = 48
        seq_len = num_ops
        ood_seq_len = ood_ops
        has_prefix_state = False

        def label_fn(seqs: np.ndarray) -> np.ndarray:
            steps_n = seqs.shape[1]
            ys = np.empty((len(seqs), steps_n), dtype=np.int64)
            eye = np.eye(3, dtype=np.int64)
            for idx, row in enumerate(seqs):
                m = eye
                for t, tok in enumerate(row):
                    m = op_mats[int(tok)] @ m
                    ys[idx, t] = oh_index[tuple(int(v) for v in m.reshape(-1))]
            return ys

        id_seqs = _sample_unique_sequences(rng, total_id, num_ops, len(op_names))
        ood_seqs = _sample_unique_sequences(rng, test_size, ood_ops, len(op_names))

    else:  # s5_seq
        gen_names, gen_perms, s5_index = _s5_generators()
        token_names = gen_names
        token_groups = {
            "transpositions": list(range(0, 5)),
            "3_cycles": list(range(5, 7)),
            "5_cycles": list(range(7, 9)),
            "double_swap": [9],
        }
        num_classes = 120
        seq_len = num_ops
        ood_seq_len = ood_ops
        has_prefix_state = False

        def label_fn(seqs: np.ndarray) -> np.ndarray:
            steps_n = seqs.shape[1]
            ys = np.empty((len(seqs), steps_n), dtype=np.int64)
            ident = (0, 1, 2, 3, 4)
            for idx, row in enumerate(seqs):
                p = ident
                for t, tok in enumerate(row):
                    p = _compose_perm(gen_perms[int(tok)], p)
                    ys[idx, t] = s5_index[p]
            return ys

        id_seqs = _sample_unique_sequences(rng, total_id, num_ops, len(gen_names))
        ood_seqs = _sample_unique_sequences(rng, test_size, ood_ops, len(gen_names))

    perm = rng.permutation(total_id)
    id_seqs = id_seqs[perm]
    id_labels = label_fn(id_seqs)
    ood_labels = label_fn(ood_seqs)

    def _split(x: np.ndarray, y: np.ndarray) -> SequenceSplit:
        return SequenceSplit(torch.from_numpy(x.copy()), torch.from_numpy(y.copy()))

    return SequenceTaskData(
        name=task,
        token_names=token_names,
        token_groups=token_groups,
        vocab_size=len(token_names),
        num_classes=num_classes,
        seq_len=seq_len,
        ood_seq_len=ood_seq_len,
        has_prefix_state=has_prefix_state,
        train=_split(id_seqs[:train_size], id_labels[:train_size]),
        val=_split(id_seqs[train_size : train_size + val_size], id_labels[train_size : train_size + val_size]),
        test=_split(id_seqs[train_size + val_size :], id_labels[train_size + val_size :]),
        ood_test=_split(ood_seqs, ood_labels),
    )


# ---------------------------------------------------------------------------
# Iso-parameter FFN blocks & Causal Transformer
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class DenseGELUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.gelu(self.w1(x)))


class DenseSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * v)


class CliffordLinearFFN(nn.Module):
    def __init__(
        self,
        heads: int,
        ff_heads: int,
        n: int,
        act: str = "gradegate",
        two_sided: bool = False,
        scrambled: bool = False,
        seed: int = 0,
        q: int = 0,
    ):
        super().__init__()
        self.heads = heads
        self.ff_heads = ff_heads
        self.n = n
        self.q = q
        self.dim = 1 << n
        self.act_name = act

        if scrambled:
            self.up = ScrambledLinear(heads, ff_heads, n, bias=True, seed=seed)
            self.down = ScrambledLinear(ff_heads, heads, n, bias=True, seed=seed + 1)
        else:
            self.up = CliffordLinear(heads, ff_heads, n, bias=True, two_sided=two_sided, q=q)
            self.down = CliffordLinear(ff_heads, heads, n, bias=True, two_sided=two_sided, q=q)

        if act == "gradegate":
            self.act: nn.Module = GradeNormGated(ff_heads, n)
        elif act == "bladegelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"unknown act {act!r}")

    def forward(self, x: Tensor) -> Tensor:
        h = self.up(x)
        h = self.act(h)
        return self.down(h)


class GeoGLUFFN(nn.Module):
    """Multi-head bilinear geometric-product FFN: ``down(prod(u, v))`` in ``Cl(n, 0)^H_ff``.

    ``mode`` selects the head-wise interaction:
    - ``product``: pure geometric product ``u * v``
    - ``silu``: ``SiLU(u) * v`` (exact Clifford analogue of SwiGLU)
    - ``sandwich``: normalised reversion sandwich ``u_hat * v * reverse(u_hat)``
    - ``scrambled``: matched non-associative control
    """

    def __init__(
        self,
        heads: int,
        ff_heads: int,
        n: int,
        clifford_linear: bool = False,
        mode: str = "product",
        seed: int = 0,
        q: int = 0,
    ):
        super().__init__()
        self.heads = heads
        self.ff_heads = ff_heads
        self.n = n
        self.q = q
        self.dim = dim = 1 << n
        self.mode = mode
        d_model = heads * dim
        d_ff = ff_heads * dim

        if clifford_linear:
            self.w12: nn.Module = CliffordLinear(heads, 2 * ff_heads, n, bias=True, q=q)
            self.w3: nn.Module = CliffordLinear(ff_heads, heads, n, bias=True, q=q)
        else:
            self.w12 = nn.Linear(d_model, 2 * d_ff)
            self.w3 = nn.Linear(d_ff, d_model)

        if mode == "scrambled":
            self.prod: nn.Module = ScrambledProduct(n, seed=seed)
        elif mode == "sandwich":
            self.prod = CliffordSandwich(n, q=q)
        elif mode in ("product", "silu"):
            self.prod = CliffordProduct(n, q=q)
        else:
            raise ValueError(f"unknown GeoGLUFFN mode {mode!r}")

    def forward(self, x: Tensor) -> Tensor:
        lead = x.shape[:-1]
        uv = self.w12(x).reshape(*lead, 2, self.ff_heads, self.dim)
        u, v = uv.unbind(dim=-3)
        if self.mode == "silu":
            u = F.silu(u)
        p = self.prod(u, v).reshape(*lead, self.ff_heads * self.dim)
        return self.w3(p)


def build_iso_ffn(
    arm: str,
    d_model: int,
    n: int,
    target_ffn_params: int,
    seed: int = 0,
    q: int = 0,
) -> tuple[nn.Module, int]:
    """Constructs the FFN for ``arm`` with hidden width chosen to match ``target_ffn_params``."""
    dim = 1 << n
    if d_model % dim != 0:
        raise ValueError(f"d_model={d_model} must be divisible by 2**n={dim}")
    heads = d_model // dim

    def _pick_int(param_fn, lo: int = 1, hi: int = 4096) -> int:
        best_k, best_err = lo, abs(param_fn(lo) - target_ffn_params)
        for k in range(lo, hi + 1):
            p = param_fn(k)
            err = abs(p - target_ffn_params)
            if err < best_err:
                best_k, best_err = k, err
            if p > target_ffn_params and err > best_err:
                break
        return best_k

    if arm == "dense-gelu":
        # 2 * d_model * d_ff + d_ff + d_model
        d_ff = _pick_int(lambda k: 2 * d_model * k + k + d_model)
        return DenseGELUFFN(d_model, d_ff), d_ff

    if arm == "dense-swiglu":
        # 3 * d_model * d_ff + 2 * d_ff + d_model
        d_ff = _pick_int(lambda k: 3 * d_model * k + 2 * k + d_model)
        return DenseSwiGLUFFN(d_model, d_ff), d_ff

    if arm == "dense-geoglu":
        # 3 * d_model * (h * dim) + 2 * h * dim + d_model
        ff_h = _pick_int(lambda h: 3 * d_model * (h * dim) + 2 * h * dim + d_model)
        return GeoGLUFFN(heads, ff_h, n, clifford_linear=False, mode="product", seed=seed, q=q), ff_h * dim

    if arm == "dense-geoglu-silu":
        ff_h = _pick_int(lambda h: 3 * d_model * (h * dim) + 2 * h * dim + d_model)
        return GeoGLUFFN(heads, ff_h, n, clifford_linear=False, mode="silu", seed=seed, q=q), ff_h * dim

    if arm == "dense-sandwich":
        ff_h = _pick_int(lambda h: 3 * d_model * (h * dim) + 2 * h * dim + d_model)
        return GeoGLUFFN(heads, ff_h, n, clifford_linear=False, mode="sandwich", seed=seed, q=q), ff_h * dim

    if arm == "scrambled-geoglu":
        ff_h = _pick_int(lambda h: 3 * d_model * (h * dim) + 2 * h * dim + d_model)
        return GeoGLUFFN(heads, ff_h, n, clifford_linear=False, mode="scrambled", seed=seed, q=q), ff_h * dim

    if arm == "clifford-gradegate":
        # 2 * heads * h * dim + (h + heads) * dim + 3 * n * h
        ff_h = _pick_int(lambda h: 2 * heads * h * dim + (h + heads) * dim + 3 * n * h)
        return CliffordLinearFFN(heads, ff_h, n, act="gradegate", seed=seed, q=q), ff_h * dim

    if arm == "clifford-bladegelu":
        ff_h = _pick_int(lambda h: 2 * heads * h * dim + (h + heads) * dim)
        return CliffordLinearFFN(heads, ff_h, n, act="bladegelu", seed=seed, q=q), ff_h * dim

    if arm == "clifford-lr-gradegate":
        ff_h = _pick_int(lambda h: 4 * heads * h * dim + (h + heads) * dim + 3 * n * h)
        return CliffordLinearFFN(heads, ff_h, n, act="gradegate", two_sided=True, seed=seed, q=q), ff_h * dim

    if arm == "clifford-geoglu":
        ff_h = _pick_int(lambda h: 3 * heads * h * dim + (2 * h + heads) * dim)
        return GeoGLUFFN(heads, ff_h, n, clifford_linear=True, mode="product", seed=seed, q=q), ff_h * dim

    if arm == "scrambled-linear":
        ff_h = _pick_int(lambda h: 2 * heads * h * dim + (h + heads) * dim + 3 * n * h)
        return CliffordLinearFFN(heads, ff_h, n, act="gradegate", scrambled=True, seed=seed, q=q), ff_h * dim

    if arm == "scrambled-bladegelu":
        ff_h = _pick_int(lambda h: 2 * heads * h * dim + (h + heads) * dim)
        return CliffordLinearFFN(heads, ff_h, n, act="bladegelu", scrambled=True, seed=seed, q=q), ff_h * dim

    raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        attn_heads: int,
        clifford: bool = False,
        n: int = 3,
        scrambled: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        if d_model % attn_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by attn_heads={attn_heads}")
        self.attn_heads = attn_heads
        self.head_dim = d_model // attn_heads
        if clifford or scrambled:
            dim = 1 << n
            h = d_model // dim
            if scrambled:
                self.qkv: nn.Module = ScrambledLinear(h, 3 * h, n, bias=False, seed=seed + 503)
                self.proj: nn.Module = ScrambledLinear(h, h, n, bias=False, seed=seed + 509)
            else:
                self.qkv = CliffordLinear(h, 3 * h, n, bias=False)
                self.proj = CliffordLinear(h, h, n, bias=False)
        else:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.attn_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, nh, T, hd)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(b, t, c))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        arm: str,
        d_model: int,
        attn_heads: int,
        n: int,
        target_ffn_params: int,
        clifford_attn: bool = False,
        seed: int = 0,
        q: int = 0,
        attn_mode: str | None = None,
        attn_use_rotor_pos: bool = False,
        attn_transport_values: bool = True,
        attn_metric_score: bool = False,
        attn_rope_base: float = 100.0,
    ):
        super().__init__()
        dim = 1 << n
        heads = d_model // dim
        use_grade_norm = arm in (
            "clifford-gradegate",
            "clifford-lr-gradegate",
            "clifford-geoglu",
        )
        use_cliff_attn = clifford_attn and arm.startswith("clifford")
        use_scram_attn = clifford_attn and arm == "scrambled-linear"
        self.norm1: nn.Module = GradeRMSNorm(heads, n) if use_grade_norm else RMSNorm(d_model)
        if attn_mode is not None:
            self.attn: nn.Module = CliffordAttention(
                d_model=d_model,
                attn_heads=attn_heads,
                n=n,
                q=q,
                mode=attn_mode,
                use_rotor_pos=attn_use_rotor_pos,
                transport_values=attn_transport_values,
                metric_score=attn_metric_score,
                rope_base=attn_rope_base,
                seed=seed,
            )
        else:
            self.attn = CausalSelfAttention(
                d_model,
                attn_heads,
                clifford=use_cliff_attn,
                n=n,
                scrambled=use_scram_attn,
                seed=seed,
            )
        self.norm2: nn.Module = GradeRMSNorm(heads, n) if use_grade_norm else RMSNorm(d_model)
        self.ffn, self.ffn_hidden_width = build_iso_ffn(arm, d_model, n, target_ffn_params, seed=seed, q=q)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SequenceTransformer(nn.Module):
    """Causal Transformer whose residual stream is viewed as ``Cl(p, q)^H``."""

    def __init__(
        self,
        arm: str,
        vocab_size: int,
        num_classes: int,
        max_len: int,
        d_model: int = 64,
        layers: int = 2,
        attn_heads: int = 4,
        n: int = 3,
        ffn_mult: int = 4,
        clifford_attn: bool = False,
        seed: int = 0,
        q: int = 0,
        attn_mode: str | None = None,
        attn_use_rotor_pos: bool = False,
        attn_transport_values: bool = True,
        attn_metric_score: bool = False,
        attn_rope_base: float = 100.0,
        drop_abs_pos: bool = False,
    ):
        super().__init__()
        dim = 1 << n
        if d_model % dim != 0:
            raise ValueError(f"d_model={d_model} must be divisible by 2**n={dim}")
        self.arm = arm
        self.d_model = d_model
        self.n = n
        self.q = q
        self.dim = dim
        self.heads = d_model // dim
        self.attn_mode = attn_mode
        self.attn_use_rotor_pos = attn_use_rotor_pos

        # Target FFN parameter count matches a standard d_ff = ffn_mult * d_model GELU FFN.
        base_d_ff = ffn_mult * d_model
        target_ffn_params = 2 * d_model * base_d_ff + base_d_ff + d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=d_model**-0.5)
        if drop_abs_pos:
            self.pos_emb: nn.Embedding | None = None
        else:
            self.pos_emb = nn.Embedding(max_len, d_model)
            nn.init.normal_(self.pos_emb.weight, std=d_model**-0.5)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    arm=arm,
                    d_model=d_model,
                    attn_heads=attn_heads,
                    n=n,
                    target_ffn_params=target_ffn_params,
                    clifford_attn=clifford_attn,
                    seed=seed + 101 * i,
                    q=q,
                    attn_mode=attn_mode,
                    attn_use_rotor_pos=attn_use_rotor_pos,
                    attn_transport_values=attn_transport_values,
                    attn_metric_score=attn_metric_score,
                    attn_rope_base=attn_rope_base,
                )
                for i in range(layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def token_multivectors(self) -> Tensor:
        """Returns learned token embeddings shaped ``(vocab_size, H, 2**n)``."""
        return self.tok_emb.weight.detach().reshape(-1, self.heads, self.dim)

    def forward(self, tokens: Tensor) -> Tensor:
        """Returns causal per-position logits of shape ``(B, T, num_classes)``."""
        b, t = tokens.shape
        x = self.tok_emb(tokens)
        if self.pos_emb is not None:
            pos = torch.arange(t, device=tokens.device)
            x = x + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return self.head(x)


def count_params(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    ffn = sum(p.numel() for blk in model.blocks for p in blk.ffn.parameters())
    return {"total": total, "ffn": ffn, "ffn_hidden_width": model.blocks[0].ffn_hidden_width}


# ---------------------------------------------------------------------------
# Training & Evaluation (validation-only selection; never peeks at test)
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    task: str
    arm: str
    supervise: str
    n: int
    d_model: int
    layers: int
    train_size: int
    seed: int
    lr: float
    wd: float
    total_params: int
    ffn_params: int
    ffn_hidden_width: int
    best_step: int
    best_val_acc: float
    test_all_acc: float
    test_final_acc: float
    ood_final_acc: float
    final_train_acc: float
    steps_to_99_val: int | None
    elapsed_sec: float


@torch.no_grad()
def _eval_accs(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    has_prefix_state: bool,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Returns ``(all_op_positions_acc, final_position_acc)``."""
    model.eval()
    offset = 1 if has_prefix_state else 0
    all_correct = 0
    all_total = 0
    final_correct = 0
    for i in range(0, len(x), batch_size):
        logits = model(x[i : i + batch_size])[:, offset:, :]  # (B, num_ops, C)
        preds = logits.argmax(dim=-1)
        targets = y[i : i + batch_size]
        all_correct += int((preds == targets).sum().item())
        all_total += targets.numel()
        final_correct += int((preds[:, -1] == targets[:, -1]).sum().item())
    return all_correct / all_total, final_correct / len(x)


def train_one(
    task_data: SequenceTaskData,
    arm: str,
    n: int = 3,
    d_model: int = 64,
    layers: int = 2,
    attn_heads: int = 4,
    supervise: str = "all",
    clifford_attn: bool = False,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 3e-3,
    wd: float = 0.05,
    eval_every: int = 50,
    seed: int = 0,
    device: str | None = None,
    return_model: bool = False,
    q: int = 0,
    attn_mode: str | None = None,
    attn_use_rotor_pos: bool = False,
    attn_transport_values: bool = True,
    attn_metric_score: bool = False,
    attn_rope_base: float = 100.0,
    drop_abs_pos: bool = False,
) -> RunResult | tuple[RunResult, SequenceTransformer]:
    if supervise not in ("all", "final"):
        raise ValueError(f"supervise must be 'all' or 'final', got {supervise!r}")
    dev = torch.device(device or pick_device())
    torch.manual_seed(seed)
    np.random.seed(seed)

    max_len = max(task_data.seq_len, task_data.ood_seq_len)
    model = SequenceTransformer(
        arm=arm,
        vocab_size=task_data.vocab_size,
        num_classes=task_data.num_classes,
        max_len=max_len,
        d_model=d_model,
        layers=layers,
        attn_heads=attn_heads,
        n=n,
        clifford_attn=clifford_attn,
        seed=seed,
        q=q,
        attn_mode=attn_mode,
        attn_use_rotor_pos=attn_use_rotor_pos,
        attn_transport_values=attn_transport_values,
        attn_metric_score=attn_metric_score,
        attn_rope_base=attn_rope_base,
        drop_abs_pos=drop_abs_pos,
    ).to(dev)
    pinfo = count_params(model)

    x_tr, y_tr = task_data.train.x.to(dev), task_data.train.y.to(dev)
    x_va, y_va = task_data.val.x.to(dev), task_data.val.y.to(dev)
    x_te, y_te = task_data.test.x.to(dev), task_data.test.y.to(dev)
    x_ood, y_ood = task_data.ood_test.x.to(dev), task_data.ood_test.y.to(dev)
    offset = 1 if task_data.has_prefix_state else 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    best_val_acc = -1.0
    best_step = 0
    best_state: dict[str, Tensor] | None = None
    steps_to_99_val: int | None = None
    val_hold = 0
    n_train = len(x_tr)
    gen = torch.Generator(device=dev).manual_seed(seed + 777)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        if batch_size >= n_train:
            bx, by = x_tr, y_tr
        else:
            idx = torch.randint(0, n_train, (batch_size,), generator=gen, device=dev)
            bx, by = x_tr[idx], y_tr[idx]

        opt.zero_grad(set_to_none=True)
        logits = model(bx)[:, offset:, :]  # (B, num_ops, C)
        if supervise == "all":
            loss = F.cross_entropy(logits.reshape(-1, task_data.num_classes), by.reshape(-1))
        else:
            loss = F.cross_entropy(logits[:, -1, :], by[:, -1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            val_all, val_final = _eval_accs(model, x_va, y_va, task_data.has_prefix_state)
            val_metric = val_final  # select checkpoints by final composed state accuracy on val
            if val_metric > best_val_acc:
                best_val_acc = val_metric
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if val_metric >= 0.99:
                val_hold += 1
                if steps_to_99_val is None and val_hold >= 3:
                    steps_to_99_val = step
            else:
                val_hold = 0

    elapsed = time.perf_counter() - t0
    _, final_train_acc = _eval_accs(model, x_tr, y_tr, task_data.has_prefix_state)

    # Restore best validation checkpoint before evaluating test & OOD once (strictly val-selected).
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    test_all_acc, test_final_acc = _eval_accs(model, x_te, y_te, task_data.has_prefix_state)
    _, ood_final_acc = _eval_accs(model, x_ood, y_ood, task_data.has_prefix_state)

    res = RunResult(
        task=task_data.name,
        arm=arm,
        supervise=supervise,
        n=n,
        d_model=d_model,
        layers=layers,
        train_size=len(task_data.train.x),
        seed=seed,
        lr=lr,
        wd=wd,
        total_params=pinfo["total"],
        ffn_params=pinfo["ffn"],
        ffn_hidden_width=pinfo["ffn_hidden_width"],
        best_step=best_step,
        best_val_acc=round(best_val_acc, 4),
        test_all_acc=round(test_all_acc, 4),
        test_final_acc=round(test_final_acc, 4),
        ood_final_acc=round(ood_final_acc, 4),
        final_train_acc=round(final_train_acc, 4),
        steps_to_99_val=steps_to_99_val,
        elapsed_sec=round(elapsed, 2),
    )
    if return_model:
        return res, model
    return res


def format_results_table(results: list[RunResult]) -> str:
    lines = [
        "| Arm | n | Params (FFN) | FFN Width | Val Final | Test All | Test Final | OOD Final | Train Final | Steps->99% | Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        s99 = str(r.steps_to_99_val) if r.steps_to_99_val is not None else "—"
        lines.append(
            f"| `{r.arm}` | {r.n} | {r.total_params:,} ({r.ffn_params:,}) | {r.ffn_hidden_width} | "
            f"{r.best_val_acc:.3f} | {r.test_all_acc:.3f} | {r.test_final_acc:.3f} | {r.ood_final_acc:.3f} | "
            f"{r.final_train_acc:.3f} | {s99} | {r.elapsed_sec:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 multi-head Clifford Transformer ablation")
    parser.add_argument("--task", choices=TASKS, default="oh_vector")
    parser.add_argument(
        "--arms",
        default="dense-gelu,dense-swiglu,clifford-gradegate,clifford-bladegelu,dense-geoglu,clifford-geoglu,scrambled-linear,scrambled-geoglu",
    )
    parser.add_argument("--n", type=int, default=3, help="Clifford algebra generators Cl(n, 0)")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--attn-heads", type=int, default=4)
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--num-ops", type=int, default=4)
    parser.add_argument("--ood-ops", type=int, default=6)
    parser.add_argument("--supervise", choices=("all", "final"), default="all")
    parser.add_argument("--clifford-attn", action="store_true", help="Also use CliffordLinear/ScrambledLinear in QKV/O")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional dir to save JSON + Markdown probe report")
    parser.add_argument("--save-models", action="store_true", help="Save best-val checkpoints in out-dir/models/")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    task_data = make_sequence_task(
        task=args.task,
        train_size=args.train_size,
        num_ops=args.num_ops,
        ood_ops=args.ood_ops,
        seed=args.seed,
    )

    results: list[RunResult] = []
    probes: dict[str, dict] = {}
    internal_probes: dict[str, dict] = {}
    for arm in arms:
        res, model = train_one(
            task_data=task_data,
            arm=arm,
            n=args.n,
            d_model=args.d_model,
            layers=args.layers,
            attn_heads=args.attn_heads,
            supervise=args.supervise,
            clifford_attn=args.clifford_attn,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            wd=args.wd,
            seed=args.seed,
            device=args.device,
            return_model=True,
        )
        results.append(res)
        probes[arm] = summarize_token_embeddings(
            model.token_multivectors(),
            task_data.token_names,
            n=args.n,
            groups=task_data.token_groups,
        )
        internal_probes[arm] = probe_transformer_internals(
            model,
            task_data.val.x,
            task_data.token_names,
            n=args.n,
            groups=task_data.token_groups,
        )
        if args.out_dir is not None and args.save_models:
            mdir = args.out_dir / "models"
            mdir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), mdir / f"{arm}.pt")
        print(
            f"[{arm:22s}] params={res.total_params:,} ffn_w={res.ffn_hidden_width:4d} "
            f"val={res.best_val_acc:.3f} test_all={res.test_all_acc:.3f} "
            f"test_fin={res.test_final_acc:.3f} ood={res.ood_final_acc:.3f} ({res.elapsed_sec:.1f}s)"
        )

    table = format_results_table(results)
    print("\n" + table)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "results.json").write_text(
            json.dumps([asdict(r) for r in results], indent=2) + "\n"
        )
        (args.out_dir / "probes.json").write_text(json.dumps(probes, indent=2) + "\n")
        (args.out_dir / "internal_probes.json").write_text(json.dumps(internal_probes, indent=2) + "\n")
        md_parts = [
            f"# Phase 1 Ablation: `{args.task}` (`Cl({args.n}, 0)`, `N={args.train_size}`, `L={args.num_ops}` -> OOD `{args.ood_ops}`)",
            "",
            table,
            "",
        ]
        for arm in arms:
            md_parts.append(format_probe_markdown(probes[arm], title=f"Token Probe: `{arm}`"))
        (args.out_dir / "report.md").write_text("\n".join(md_parts) + "\n")

        int_parts = [
            f"# Internal Multivector Probes: `{args.task}` (`Cl({args.n}, 0)`, `N={args.train_size}`)",
            "",
            table,
            "",
        ]
        for arm in arms:
            int_parts.append(format_internal_probe_markdown(internal_probes[arm], title=f"Internal Probe: `{arm}`"))
        (args.out_dir / "internal_probes.md").write_text("\n".join(int_parts) + "\n")


if __name__ == "__main__":
    main()
