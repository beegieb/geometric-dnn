"""Phase 2 (Step 3): Multi-head Clifford Nano-Transformer on SCAN compositional language.

Generates the exact 20,910-example Lake & Baroni (2018) SCAN dataset deterministically from its
context-free grammar and trains iso-parameter causal decoder-only Transformers comparing:
    dense-gelu          standard Linear -> GELU -> Linear
    dense-swiglu        standard Linear -> SiLU(u) * v -> Linear
    dense-geoglu        Linear -> head-wise Cl(n, 0) geometric product u * v -> Linear
    dense-geoglu-silu   Linear -> head-wise SiLU(u) * v -> Linear
    dense-sandwich      Linear -> head-wise normalised sandwich u_hat * v * reverse(u_hat) -> Linear
    scrambled-geoglu    Linear -> matched non-associative scrambled product -> Linear

Supported splits:
    simple          i.i.d. disjoint train / val / test split at arbitrary train_size
    addprim_jump    train sees 'jump' ONLY as the bare primitive ('jump' -> 'I_JUMP');
                    test evaluates all composed commands containing 'jump'
    length          train on action sequences of length <= 22; test on lengths >= 24

Example:
    uv run python -m gdnn.experiments.scan_clifford run --split simple --train-size 1000 --steps 2000 --out-dir results/phase2_scan/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..algebra import pick_device
from ..probes import (
    format_internal_probe_markdown,
    format_probe_markdown,
    probe_transformer_internals,
    summarize_token_embeddings,
)
from .seq_clifford import RMSNorm, TransformerBlock, count_params

SCAN_ARMS = (
    "dense-gelu",
    "dense-swiglu",
    "dense-geoglu",
    "dense-geoglu-silu",
    "dense-sandwich",
    "scrambled-geoglu",
)

SCAN_SPLITS = ("simple", "addprim_jump", "length")

# Unified vocabulary (22 tokens): 3 special + 13 English input words + 6 action outputs.
SPECIAL_TOKENS = ("<PAD>", "<SEP>", "<EOS>")
INPUT_TOKENS = (
    "walk",
    "look",
    "run",
    "jump",
    "turn",
    "left",
    "right",
    "opposite",
    "around",
    "twice",
    "thrice",
    "and",
    "after",
)
ACTION_TOKENS = (
    "I_WALK",
    "I_LOOK",
    "I_RUN",
    "I_JUMP",
    "I_TURN_LEFT",
    "I_TURN_RIGHT",
)
VOCAB = SPECIAL_TOKENS + INPUT_TOKENS + ACTION_TOKENS
TOK2ID = {tok: i for i, tok in enumerate(VOCAB)}
PAD_ID = TOK2ID["<PAD>"]
SEP_ID = TOK2ID["<SEP>"]
EOS_ID = TOK2ID["<EOS>"]

SCAN_TOKEN_GROUPS: dict[str, list[int]] = {
    "verbs": [TOK2ID[t] for t in ("walk", "look", "run", "jump", "turn")],
    "directions": [TOK2ID[t] for t in ("left", "right")],
    "spatial_mods": [TOK2ID[t] for t in ("opposite", "around")],
    "repeat_mods": [TOK2ID[t] for t in ("twice", "thrice")],
    "conjunctions": [TOK2ID[t] for t in ("and", "after")],
    "actions": [TOK2ID[t] for t in ACTION_TOKENS],
}


# ---------------------------------------------------------------------------
# Exact Lake & Baroni (2018) SCAN grammar (20,910 unique examples)
# ---------------------------------------------------------------------------

def generate_all_scan() -> list[tuple[list[str], list[str]]]:
    """Generates all 20,910 unique ``(command_tokens, action_tokens)`` pairs of SCAN."""
    prims = [("walk", "I_WALK"), ("look", "I_LOOK"), ("run", "I_RUN"), ("jump", "I_JUMP")]
    dirs = [("left", "I_TURN_LEFT"), ("right", "I_TURN_RIGHT")]

    # Base verb phrases V (34 phrases)
    vp: list[tuple[list[str], list[str]]] = []
    for w, act in prims:
        vp.append(([w], [act]))
        for d, turn in dirs:
            vp.append(([w, d], [turn, act]))
            vp.append(([w, "opposite", d], [turn, turn, act]))
            vp.append(([w, "around", d], [turn, act] * 4))
    for d, turn in dirs:
        vp.append((["turn", d], [turn]))
        vp.append((["turn", "opposite", d], [turn, turn]))
        vp.append((["turn", "around", d], [turn] * 4))
    assert len(vp) == 34

    # Repetition clauses S (102 clauses)
    clauses: list[tuple[list[str], list[str]]] = []
    for cmd, acts in vp:
        clauses.append((cmd, acts))
        clauses.append((cmd + ["twice"], acts * 2))
        clauses.append((cmd + ["thrice"], acts * 3))
    assert len(clauses) == 102

    # Full commands C (102 + 102*102 + 102*102 = 20,910)
    all_pairs: list[tuple[list[str], list[str]]] = list(clauses)
    for c1, a1 in clauses:
        for c2, a2 in clauses:
            all_pairs.append((c1 + ["and"] + c2, a1 + a2))
            all_pairs.append((c1 + ["after"] + c2, a2 + a1))
    assert len(all_pairs) == 20_910
    return all_pairs


@dataclass
class ScanSplitTensors:
    tokens: Tensor  # (N, max_seq_len) int64: [cmd..., <SEP>, act..., <EOS>, <PAD>...]
    loss_mask: Tensor  # (N, max_seq_len - 1) bool: True on predicted target positions (acts + <EOS>)
    prompts: list[list[int]]  # [cmd..., <SEP>] for exact autoregressive generation
    targets: list[list[int]]  # [act..., <EOS>]


@dataclass
class ScanDataset:
    split: str
    train: ScanSplitTensors
    val: ScanSplitTensors
    test: ScanSplitTensors
    max_seq_len: int


def _encode_examples(
    examples: list[tuple[list[str], list[str]]],
    max_seq_len: int,
) -> ScanSplitTensors:
    n = len(examples)
    toks = torch.full((n, max_seq_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((n, max_seq_len - 1), dtype=torch.bool)
    prompts: list[list[int]] = []
    targets: list[list[int]] = []

    for i, (cmd, acts) in enumerate(examples):
        p_ids = [TOK2ID[w] for w in cmd] + [SEP_ID]
        t_ids = [TOK2ID[a] for a in acts] + [EOS_ID]
        seq = p_ids + t_ids
        assert len(seq) <= max_seq_len, f"sequence length {len(seq)} exceeds max_seq_len={max_seq_len}"
        toks[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        # In next-token prediction, input position j predicts token j+1.
        # Target tokens start at index len(p_ids) in seq, so input positions are [len(p_ids)-1, len(seq)-2].
        start = len(p_ids) - 1
        end = len(seq) - 1
        mask[i, start:end] = True
        prompts.append(p_ids)
        targets.append(t_ids)

    return ScanSplitTensors(tokens=toks, loss_mask=mask, prompts=prompts, targets=targets)


def make_scan_dataset(
    split: str = "simple",
    train_size: int = 2000,
    val_size: int = 512,
    test_size: int = 1024,
    seed: int = 0,
) -> ScanDataset:
    """Builds disjoint train/val/test splits for SCAN."""
    if split not in SCAN_SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {SCAN_SPLITS}")

    all_pairs = generate_all_scan()
    # Max length across all 20,910 examples: cmd <= 9, <SEP> 1, acts <= 48, <EOS> 1 => 59 -> pad to 64.
    max_seq_len = 64
    rng = np.random.default_rng(seed + 4242)

    if split == "simple":
        perm = rng.permutation(len(all_pairs))
        need = train_size + val_size + test_size
        if need > len(all_pairs):
            raise ValueError(f"requested {need} examples > {len(all_pairs)}")
        tr_ex = [all_pairs[i] for i in perm[:train_size]]
        va_ex = [all_pairs[i] for i in perm[train_size : train_size + val_size]]
        te_ex = [all_pairs[i] for i in perm[train_size + val_size : need]]

    elif split == "addprim_jump":
        bare_jump = [ex for ex in all_pairs if ex[0] == ["jump"]]
        no_jump = [ex for ex in all_pairs if "jump" not in ex[0]]
        comp_jump = [ex for ex in all_pairs if "jump" in ex[0] and ex[0] != ["jump"]]

        perm_no = rng.permutation(len(no_jump))
        perm_comp = rng.permutation(len(comp_jump))
        # Include bare 'jump' in train (repeated mildly so minibatches actually see it!).
        n_no = min(train_size, len(no_jump) - val_size)
        tr_no = [no_jump[i] for i in perm_no[:n_no]]
        # Repeat bare 'jump' ~1% of train_size so it's reliably learned alongside other primitives.
        jump_reps = max(1, n_no // 100)
        tr_ex = tr_no + bare_jump * jump_reps
        # Val uses held-out non-jump commands (strictly zero leakage of test compositional jump!).
        va_ex = [no_jump[i] for i in perm_no[n_no : n_no + val_size]]
        te_ex = [comp_jump[i] for i in perm_comp[: min(test_size, len(comp_jump))]]

    else:  # length
        short = [ex for ex in all_pairs if len(ex[1]) <= 22]
        long_ex = [ex for ex in all_pairs if len(ex[1]) >= 24]
        perm_s = rng.permutation(len(short))
        perm_l = rng.permutation(len(long_ex))
        n_tr = min(train_size, len(short) - val_size)
        tr_ex = [short[i] for i in perm_s[:n_tr]]
        va_ex = [short[i] for i in perm_s[n_tr : n_tr + val_size]]
        te_ex = [long_ex[i] for i in perm_l[: min(test_size, len(long_ex))]]

    return ScanDataset(
        split=split,
        train=_encode_examples(tr_ex, max_seq_len),
        val=_encode_examples(va_ex, max_seq_len),
        test=_encode_examples(te_ex, max_seq_len),
        max_seq_len=max_seq_len,
    )


# ---------------------------------------------------------------------------
# Causal Decoder-Only Nano-Transformer
# ---------------------------------------------------------------------------

class ScanNanoTransformer(nn.Module):
    """Autoregressive causal Nano-Transformer whose FFN swaps cleanly across Clifford arms."""

    def __init__(
        self,
        arm: str,
        vocab_size: int = len(VOCAB),
        max_len: int = 64,
        d_model: int = 96,
        layers: int = 3,
        attn_heads: int = 4,
        n: int = 3,
        ffn_mult: int = 4,
        seed: int = 0,
    ):
        super().__init__()
        dim = 1 << n
        if d_model % dim != 0:
            raise ValueError(f"d_model={d_model} must be divisible by 2**n={dim}")
        self.arm = arm
        self.d_model = d_model
        self.n = n
        self.dim = dim
        self.heads = d_model // dim
        self.max_len = max_len

        base_d_ff = ffn_mult * d_model
        target_ffn_params = 2 * d_model * base_d_ff + base_d_ff + d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=d_model**-0.5)
        nn.init.normal_(self.pos_emb.weight, std=d_model**-0.5)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    arm=arm,
                    d_model=d_model,
                    attn_heads=attn_heads,
                    n=n,
                    target_ffn_params=target_ffn_params,
                    seed=seed + 131 * i,
                )
                for i in range(layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def token_multivectors(self) -> Tensor:
        return self.tok_emb.weight.detach().reshape(-1, self.heads, self.dim)

    def forward(self, tokens: Tensor) -> Tensor:
        _, t = tokens.shape
        pos = torch.arange(t, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.final_norm(x))


# ---------------------------------------------------------------------------
# Evaluation (teacher-forced token acc + true greedy autoregressive exact match)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_teacher_forced(
    model: nn.Module,
    split: ScanSplitTensors,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float, float]:
    """Returns ``(loss, token_acc, teacher_forced_seq_exact_acc)`` on target positions."""
    model.eval()
    toks = split.tokens.to(device)
    mask = split.loss_mask.to(device)
    total_loss = 0.0
    total_toks = 0
    correct_toks = 0
    exact_seqs = 0

    for i in range(0, len(toks), batch_size):
        bt = toks[i : i + batch_size]
        bm = mask[i : i + batch_size]
        logits = model(bt[:, :-1])  # (B, T-1, V)
        targets = bt[:, 1:]
        loss_flat = F.cross_entropy(
            logits[bm], targets[bm], reduction="sum"
        )
        total_loss += float(loss_flat.item())
        preds = logits.argmax(dim=-1)
        match = (preds == targets) | (~bm)
        correct_toks += int(((preds == targets) & bm).sum().item())
        total_toks += int(bm.sum().item())
        exact_seqs += int(match.all(dim=-1).sum().item())

    return total_loss / max(total_toks, 1), correct_toks / max(total_toks, 1), exact_seqs / len(toks)


@torch.no_grad()
def eval_autoregressive_exact(
    model: ScanNanoTransformer,
    split: ScanSplitTensors,
    device: torch.device,
    batch_size: int = 128,
) -> float:
    """True greedy autoregressive decoding exact-sequence-match accuracy (official SCAN metric)."""
    model.eval()
    # Group prompts by identical prompt length so we can decode cleanly in parallel batches!
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, p in enumerate(split.prompts):
        by_len[len(p)].append(idx)

    exact = 0
    max_len = model.max_len
    for plen, indices in by_len.items():
        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            seq = torch.tensor([split.prompts[i] for i in batch_ids], dtype=torch.long, device=device)
            finished = torch.zeros(len(batch_ids), dtype=torch.bool, device=device)
            max_new = max_len - plen
            for _ in range(max_new):
                logits = model(seq)[:, -1, :]
                nxt = logits.argmax(dim=-1)
                seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=-1)
                finished |= nxt == EOS_ID
                if finished.all():
                    break
            gen = seq[:, plen:].cpu().tolist()
            for bi, orig_idx in enumerate(batch_ids):
                # Truncate generated sequence at first <EOS> (inclusive).
                g = gen[bi]
                if EOS_ID in g:
                    g = g[: g.index(EOS_ID) + 1]
                if g == split.targets[orig_idx]:
                    exact += 1
    return exact / len(split.prompts)


# ---------------------------------------------------------------------------
# Training + Sweep Runner
# ---------------------------------------------------------------------------

@dataclass
class ScanRunResult:
    split: str
    arm: str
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
    best_val_loss: float
    best_val_tok_acc: float
    best_val_tf_seq_acc: float
    test_loss: float
    test_tok_acc: float
    test_tf_seq_acc: float
    test_gen_exact_acc: float
    elapsed_sec: float


def train_scan_one(
    dataset: ScanDataset,
    arm: str,
    n: int = 3,
    d_model: int = 96,
    layers: int = 3,
    attn_heads: int = 4,
    steps: int = 2500,
    batch_size: int = 64,
    lr: float = 3e-3,
    wd: float = 0.1,
    eval_every: int = 100,
    seed: int = 0,
    device: str | None = None,
    return_model: bool = False,
) -> ScanRunResult | tuple[ScanRunResult, ScanNanoTransformer]:
    dev = torch.device(device or pick_device())
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ScanNanoTransformer(
        arm=arm,
        vocab_size=len(VOCAB),
        max_len=dataset.max_seq_len,
        d_model=d_model,
        layers=layers,
        attn_heads=attn_heads,
        n=n,
        seed=seed,
    ).to(dev)
    pinfo = count_params(model)

    tr_toks = dataset.train.tokens.to(dev)
    tr_mask = dataset.train.loss_mask.to(dev)
    n_train = len(tr_toks)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    gen = torch.Generator(device=dev).manual_seed(seed + 909)

    best_val_key = (-1.0, -1.0, -1e9)  # (tf_seq_acc, tok_acc, -loss) — strictly val-only!
    best_val_stats = (99.0, 0.0, 0.0)
    best_step = 0
    best_state: dict[str, Tensor] | None = None

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_train, (min(batch_size, n_train),), generator=gen, device=dev)
        bt = tr_toks[idx]
        bm = tr_mask[idx]

        opt.zero_grad(set_to_none=True)
        logits = model(bt[:, :-1])
        loss = F.cross_entropy(logits[bm], bt[:, 1:][bm])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            v_loss, v_tok, v_seq = eval_teacher_forced(model, dataset.val, dev)
            key = (v_seq, v_tok, -v_loss)
            if key > best_val_key:
                best_val_key = key
                best_val_stats = (v_loss, v_tok, v_seq)
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    te_loss, te_tok, te_tf_seq = eval_teacher_forced(model, dataset.test, dev)
    te_gen_exact = eval_autoregressive_exact(model, dataset.test, dev)

    res = ScanRunResult(
        split=dataset.split,
        arm=arm,
        n=n,
        d_model=d_model,
        layers=layers,
        train_size=len(dataset.train.tokens),
        seed=seed,
        lr=lr,
        wd=wd,
        total_params=pinfo["total"],
        ffn_params=pinfo["ffn"],
        ffn_hidden_width=pinfo["ffn_hidden_width"],
        best_step=best_step,
        best_val_loss=round(best_val_stats[0], 4),
        best_val_tok_acc=round(best_val_stats[1], 4),
        best_val_tf_seq_acc=round(best_val_stats[2], 4),
        test_loss=round(te_loss, 4),
        test_tok_acc=round(te_tok, 4),
        test_tf_seq_acc=round(te_tf_seq, 4),
        test_gen_exact_acc=round(te_gen_exact, 4),
        elapsed_sec=round(elapsed, 2),
    )
    if return_model:
        return res, model
    return res


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _fmt_ms(vals: list[float]) -> str:
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{statistics.mean(vals):.3f}±{statistics.stdev(vals):.3f}"


def _scan_3d_word_angles(probe: dict) -> list[str]:
    """Computes clean centered 3D angles for canonical SCAN English word pairs."""
    pairs_vec = [
        ("left", "right"),
        ("walk", "run"),
        ("walk", "jump"),
        ("run", "jump"),
        ("walk", "look"),
    ]
    pairs_biv = [
        ("left", "right"),
        ("and", "after"),
        ("twice", "thrice"),
        ("opposite", "around"),
    ]
    lines: list[str] = []

    def _report_sub(label: str, sub: dict) -> None:
        if "geometry_3d" not in sub:
            return
        toks = [t["token"] for t in sub["tokens"]]
        idx = {t: i for i, t in enumerate(toks)}
        for sub_name, pair_list in (("vector_3d", pairs_vec), ("bivector_axis_3d", pairs_biv)):
            arr = np.array(sub["geometry_3d"][sub_name], dtype=np.float64)  # (V, H, 3)
            # Center across English input tokens (indices 3..15) so shared bias drops out.
            in_ids = [idx[w] for w in INPUT_TOKENS]
            c_arr = arr.copy()
            c_arr[in_ids] -= c_arr[in_ids].mean(axis=0, keepdims=True)
            norms = np.linalg.norm(c_arr[in_ids], axis=-1).mean(axis=0)
            h = int(np.argmax(norms))
            parts = []
            for a, b in pair_list:
                va, vb = c_arr[idx[a], h], c_arr[idx[b], h]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if na > 1e-8 and nb > 1e-8:
                    deg = math.degrees(math.acos(float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))))
                    parts.append(f"{a}↔{b}: {deg:.1f}°")
            lines.append(f"- `{label}` `{sub_name}` (top head {h}, norm={norms[h]:.3f}): " + ", ".join(parts))

    _report_sub("tok_emb", probe["embedding_probe"])
    for layer in probe["layers"]:
        li = layer["layer"]
        if "u_by_token" in layer:
            _report_sub(f"L{li}.u_by_token", layer["u_by_token"])
            _report_sub(f"L{li}.v_by_token", layer["v_by_token"])
    return lines


def cmd_tune(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "tune_runs.jsonl"
    existing = _load_jsonl(log_path)
    done = {(r["arm"], float(r["lr"]), float(r["wd"]), int(r["seed"])) for r in existing}

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    wds = [float(x) for x in args.wds.split(",") if x.strip()]

    ds = make_scan_dataset(split=args.split, train_size=args.train_size, seed=args.seed)
    rows = list(existing)
    for arm in arms:
        for lr in lrs:
            for wd in wds:
                key = (arm, lr, wd, args.seed)
                if key in done:
                    continue
                res = train_scan_one(
                    dataset=ds,
                    arm=arm,
                    n=args.n,
                    d_model=args.d_model,
                    layers=args.layers,
                    attn_heads=args.attn_heads,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=lr,
                    wd=wd,
                    seed=args.seed,
                    device=args.device,
                )
                row = {"stage": "tune", **asdict(res)}
                _append_jsonl(log_path, row)
                rows.append(row)
                done.add(key)
                print(
                    f"[tune scan/{args.split} {arm:18s} lr={lr:<6g} wd={wd:<4g}] "
                    f"val_seq={res.best_val_tf_seq_acc:.3f} val_tok={res.best_val_tok_acc:.3f} "
                    f"test_exact={res.test_gen_exact_acc:.3f} ({res.elapsed_sec:.1f}s)"
                )

    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    best_hparams = {}
    lines = [
        f"# SCAN Val-Only Tune: `{args.split}` (`Cl({args.n}, 0)`, `N={args.train_size}`, `d={args.d_model}`, `L={args.layers}`, `steps={args.steps}`)",
        "",
        "| Arm | Best lr | Best wd | Val TF-Seq | Val Tok | Test Exact | Params | Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        cands = by_arm.get(arm, [])
        if not cands:
            continue
        best = max(cands, key=lambda r: (r["best_val_tf_seq_acc"], r["best_val_tok_acc"], -r["best_val_loss"]))
        best_hparams[arm] = {"lr": best["lr"], "wd": best["wd"], "best_val_tf_seq_acc": best["best_val_tf_seq_acc"]}
        lines.append(
            f"| `{arm}` | `{best['lr']:g}` | `{best['wd']:g}` | **{best['best_val_tf_seq_acc']:.3f}** | "
            f"{best['best_val_tok_acc']:.3f} | {best['test_gen_exact_acc']:.3f} | "
            f"{best['total_params']:,} | {best['elapsed_sec']:.1f} |"
        )
    (out_dir / "best_hparams.json").write_text(json.dumps(best_hparams, indent=2) + "\n")
    (out_dir / "tune_report.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def cmd_sweep(args: argparse.Namespace) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{args.split}_sweep_runs.jsonl"
    existing = _load_jsonl(log_path)
    done = {(r["split"], r["arm"], int(r["train_size"]), int(r["seed"])) for r in existing}

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    train_sizes = [int(x) for x in args.train_sizes.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    raw_hp = json.loads(args.from_tune.read_text()) if (args.from_tune and args.from_tune.exists()) else {}
    hparams = {
        arm: (float(raw_hp[arm]["lr"]), float(raw_hp[arm]["wd"])) if arm in raw_hp else (args.lr, args.wd)
        for arm in arms
    }

    rows = list(existing)
    probe_payload: dict[str, dict] = {}
    probe_md: list[str] = []

    for train_size in train_sizes:
        for seed in seeds:
            ds = make_scan_dataset(split=args.split, train_size=train_size, seed=seed)
            for arm in arms:
                lr, wd = hparams[arm]
                key = (args.split, arm, train_size, seed)
                want_probe = (
                    args.probe_train_size is not None
                    and train_size == args.probe_train_size
                    and seed == seeds[0]
                )
                if key in done and not want_probe:
                    continue
                res, model = train_scan_one(
                    dataset=ds,
                    arm=arm,
                    n=args.n,
                    d_model=args.d_model,
                    layers=args.layers,
                    attn_heads=args.attn_heads,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=lr,
                    wd=wd,
                    seed=seed,
                    device=args.device,
                    return_model=True,
                )
                if key not in done:
                    row = {"stage": "sweep", **asdict(res), "train_size": train_size, "actual_train_size": res.train_size}
                    _append_jsonl(log_path, row)
                    rows.append(row)
                    done.add(key)
                if want_probe:
                    probe = probe_transformer_internals(
                        model, ds.val.tokens, list(VOCAB), n=args.n, groups=SCAN_TOKEN_GROUPS
                    )
                    probe_payload[arm] = probe
                    probe_md.append(format_internal_probe_markdown(probe, title=f"SCAN Probe: `{arm}` (`{args.split}`, N={train_size})"))
                    probe_md.append("### Canonical SCAN English Word 3D Angles\n" + "\n".join(_scan_3d_word_angles(probe)) + "\n")
                print(
                    f"[scan/{args.split} N={train_size:4d} s={seed} {arm:18s}] "
                    f"val_seq={res.best_val_tf_seq_acc:.3f} test_tok={res.test_tok_acc:.3f} "
                    f"test_exact={res.test_gen_exact_acc:.3f} ({res.elapsed_sec:.1f}s)"
                )

    grid: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if r["split"] == args.split and int(r["train_size"]) in train_sizes and int(r["seed"]) in seeds:
            grid[(r["arm"], int(r["train_size"]))].append(r)

    n_hdr = " | ".join(f"N={sz}" for sz in train_sizes)
    sep = " | ".join(["---:"] * len(train_sizes))
    lines = [
        f"# SCAN Sweep: `{args.split}` (`Cl({args.n}, 0)`, `d={args.d_model}`, `L={args.layers}`, seeds `{seeds}`, `steps={args.steps}`)",
        "",
        "## Official Test Exact Sequence Match Accuracy (mean ± std, greedy autoregressive)",
        f"| Arm | (lr, wd) | Params | {n_hdr} | Mean Time (s) |",
        f"| :--- | :--- | ---: | {sep} | ---: |",
    ]
    for arm in arms:
        lr, wd = hparams[arm]
        cols = [_fmt_ms([r["test_gen_exact_acc"] for r in grid[(arm, sz)]]) for sz in train_sizes]
        all_a = [r for sz in train_sizes for r in grid[(arm, sz)]]
        params = f"{all_a[0]['total_params']:,}" if all_a else "—"
        t_mean = f"{statistics.mean(r['elapsed_sec'] for r in all_a):.1f}" if all_a else "—"
        lines.append(f"| `{arm}` | `({lr:g}, {wd:g})` | {params} | {' | '.join(cols)} | {t_mean} |")

    lines += [
        "",
        "## Test Token Accuracy (mean ± std, teacher-forced)",
        f"| Arm | {n_hdr} |",
        f"| :--- | {sep} |",
    ]
    for arm in arms:
        cols = [_fmt_ms([r["test_tok_acc"] for r in grid[(arm, sz)]]) for sz in train_sizes]
        lines.append(f"| `{arm}` | {' | '.join(cols)} |")

    report = "\n".join(lines) + "\n"
    (out_dir / f"{args.split}_report.md").write_text(report)
    if probe_payload:
        (out_dir / f"{args.split}_internal_probes.json").write_text(json.dumps(probe_payload, indent=2) + "\n")
        (out_dir / f"{args.split}_results_probe_seed.json").write_text(
            json.dumps([r for r in rows if int(r["train_size"]) == args.probe_train_size and int(r["seed"]) == seeds[0]], indent=2) + "\n"
        )
        (out_dir / f"{args.split}_probes.md").write_text("\n".join(probe_md) + "\n")
    print("\n" + report)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", choices=SCAN_SPLITS, default="simple")
    p.add_argument("--arms", default=",".join(SCAN_ARMS))
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--attn-heads", type=int, default=4)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", type=Path, required=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Clifford Nano-Transformer on SCAN")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tune = sub.add_parser("tune", help="Val-only (lr, wd) grid on seed 0")
    _add_common(p_tune)
    p_tune.add_argument("--train-size", type=int, default=1000)
    p_tune.add_argument("--lrs", default="1e-3,3e-3,6e-3")
    p_tune.add_argument("--wds", default="0.05,0.2")
    p_tune.add_argument("--seed", type=int, default=0)
    p_tune.set_defaults(func=cmd_tune)

    p_sw = sub.add_parser("sweep", help="Multi-seed sample-efficiency or compositional sweep")
    _add_common(p_sw)
    p_sw.add_argument("--train-sizes", default="500,1000,2000,4000")
    p_sw.add_argument("--seeds", default="1,2,3")
    p_sw.add_argument("--from-tune", type=Path, default=None)
    p_sw.add_argument("--lr", type=float, default=3e-3)
    p_sw.add_argument("--wd", type=float, default=0.1)
    p_sw.add_argument("--probe-train-size", type=int, default=2000)
    p_sw.set_defaults(func=cmd_sweep)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
