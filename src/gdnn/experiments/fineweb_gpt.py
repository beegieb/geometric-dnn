"""FineWeb-Edu GPT-scale trainer (50M / 124M) for Spacetime Algebra Cl(3, 1) experiments.

Streams pre-tokenized GPT-2 BPE binary shards (uint16, 100M tokens/shard, magic 20240520)
from HuggingFace ``kjj0/finewebedu10B-gpt2`` — the exact community FineWeb-Edu benchmark
shards used by ``llm.c`` and ``modded-nanogpt`` — so validation cross-entropy loss and
downstream zero-shot evals are directly comparable to published GPT-2 124M baselines.

Features:
- Exact iso-parameter comparisons across ``std-swiglu``, ``diag-swiglu``, ``sta-swiglu``,
  ``sta-full``, ``sta-tok-swiglu``, ``sta-tok-full``.
- Native orthonormal ``M_4(R)`` Cl(3, 1) kernels (zero basis-transform overhead during training;
  lossless recovery of Cl(3, 1) blades for interpretability probes).
- Resumable training checkpoints (``latest.pt`` & ``best.pt`` with optimizer, step, shard
  cursor, and RNG state) so long Colab runs survive VM timeouts cleanly.
- Structured JSONL logging + auto-generated ``report.md`` summary & sample-efficiency curves.

Example (Colab A100, 50M x 1B tokens):
    python3 -m gdnn.experiments.fineweb_gpt \\
        --preset 50m \\
        --arms std-swiglu,diag-swiglu,sta-swiglu,sta-full \\
        --total-tokens 1000000000 \\
        --tokens-per-step 262144 \\
        --micro-batch 32 \\
        --lr 1e-3 --compile \\
        --out-dir results/phase5_fineweb_50m
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..algebra import pick_device
from ..gpt import GPT_ARMS, GPT_PRESETS, CliffordGPT, GPTConfig

HF_DATASET_REPO = "kjj0/finewebedu10B-gpt2"
HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_DATASET_REPO}/tree/main"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main"
SHARD_MAGIC = 20240520
HEADER_INTS = 256


# ---------------------------------------------------------------------------
# Pre-tokenized FineWeb-Edu binary shard management (zero extra pip deps)
# ---------------------------------------------------------------------------


def list_remote_shards(repo_tree_url: str = HF_TREE_API) -> tuple[list[str], list[str]]:
    """Query HuggingFace tree API to discover exact sorted train and val `.bin` filenames."""
    req = urllib.request.Request(repo_tree_url, headers={"User-Agent": "geometric-dnn/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    bins = sorted(item["path"] for item in items if item.get("path", "").endswith(".bin"))
    val_files = [p for p in bins if "val" in p]
    train_files = [p for p in bins if "train" in p]
    if not val_files or not train_files:
        raise RuntimeError(f"Could not locate train/val .bin shards in {repo_tree_url}; found {bins[:10]}")
    return train_files, val_files


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > HEADER_INTS * 4:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading {dest.name} ...", flush=True)
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": "geometric-dnn/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    mb = dest.stat().st_size / (1024 * 1024)
    dt = max(time.perf_counter() - t0, 1e-3)
    print(f"  saved {dest.name} ({mb:.1f} MB in {dt:.1f}s, {mb / dt:.1f} MB/s)", flush=True)
    return dest


def load_bin_shard(path: Path) -> np.memmap:
    """Validate an llm.c / modded-nanogpt uint16 `.bin` shard and return a read-only memmap."""
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if header.size < 3 or int(header[0]) != SHARD_MAGIC:
        raise ValueError(f"Unexpected shard magic in {path}: got {header[:3].tolist()}, expected {SHARD_MAGIC}")
    ntok = int(header[2])
    tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(ntok,))
    return tokens


def ensure_fineweb_shards(data_dir: Path, total_tokens: int, max_shards: int | None = None) -> tuple[list[Path], Path]:
    """Ensure local FineWeb-Edu val shard and enough train shards to cover ``total_tokens``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    # 100M tokens per shard -> request ceil(total_tokens / 100M) shards (at least 1).
    need_train = max(1, math.ceil(total_tokens / 100_000_000))
    if max_shards is not None:
        need_train = min(need_train, max_shards)

    existing_val = sorted(data_dir.glob("*val*.bin"))
    existing_train = sorted(data_dir.glob("*train*.bin"))
    if existing_val and len(existing_train) >= need_train:
        return existing_train[:need_train], existing_val[0]

    remote_train, remote_val = list_remote_shards()
    val_name = remote_val[0]
    val_path = _download_file(f"{HF_RESOLVE_BASE}/{val_name}", data_dir / Path(val_name).name)

    selected_train = remote_train[:need_train]
    train_paths = [
        _download_file(f"{HF_RESOLVE_BASE}/{name}", data_dir / Path(name).name)
        for name in selected_train
    ]
    return train_paths, val_path


class ShardDataLoader:
    """Deterministic sequential memmap loader across uint16 FineWeb-Edu `.bin` shards."""

    def __init__(self, shard_paths: list[Path], batch_size: int, seq_len: int):
        self.shard_paths = shard_paths
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.shard_idx = 0
        self.pos = 0
        self.tokens = load_bin_shard(self.shard_paths[0])

    def state_dict(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "pos": self.pos}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.shard_idx = int(state["shard_idx"]) % len(self.shard_paths)
        self.tokens = load_bin_shard(self.shard_paths[self.shard_idx])
        self.pos = int(state["pos"])

    def reset(self) -> None:
        self.shard_idx = 0
        self.pos = 0
        self.tokens = load_bin_shard(self.shard_paths[0])

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = self.batch_size, self.seq_len
        span = b * t + 1
        if self.pos + span > len(self.tokens):
            self.shard_idx = (self.shard_idx + 1) % len(self.shard_paths)
            self.tokens = load_bin_shard(self.shard_paths[self.shard_idx])
            self.pos = 0
        buf = np.asarray(self.tokens[self.pos : self.pos + span], dtype=np.int64)
        self.pos += b * t
        x = torch.from_numpy(buf[:-1]).view(b, t)
        y = torch.from_numpy(buf[1:]).view(b, t)
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


class SyntheticDataLoader:
    """Deterministic synthetic token loader for local smoke tests and throughput benchmarks."""

    def __init__(self, vocab_size: int, batch_size: int, seq_len: int, seed: int = 0):
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.gen = torch.Generator().manual_seed(seed)
        self.pos = 0

    def state_dict(self) -> dict[str, int]:
        return {"pos": self.pos}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.pos = int(state["pos"])

    def reset(self) -> None:
        self.pos = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        self.pos += self.batch_size * self.seq_len
        toks = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len + 1), generator=self.gen)
        return toks[:, :-1].to(device), toks[:, 1:].to(device)


# ---------------------------------------------------------------------------
# Training, validation, checkpointing, and report generation
# ---------------------------------------------------------------------------


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_val(
    model: torch.nn.Module,
    val_loader: ShardDataLoader | SyntheticDataLoader,
    val_batches: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> tuple[float, float]:
    model.eval()
    val_loader.reset()
    total_loss = 0.0
    for _ in range(val_batches):
        x, y = val_loader.next_batch(device)
        if autocast_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        total_loss += float(loss.item())
    model.train()
    mean_loss = total_loss / max(val_batches, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def _save_eval_checkpoint(
    path: Path,
    raw_model: CliffordGPT,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    arm: str,
    preset: str,
    seed: int,
    sync_dir: Path | None = None,
    sync_rel: str | None = None,
) -> None:
    """Save compact bf16 model-only checkpoint (~103 MB at 50M, ~247 MB at 124M) for eval & probing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    state_bf16 = {
        k: (v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    payload = {
        "arm": arm,
        "preset": preset,
        "seed": seed,
        "cfg": raw_model.cfg.to_dict(),
        "model": state_bf16,
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "gate_summary": raw_model.head_gate_summary(),
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    if sync_dir is not None and sync_rel is not None:
        dst = sync_dir / sync_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def _save_checkpoint(
    path: Path,
    raw_model: CliffordGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    train_loader_state: dict,
    arm: str,
    preset: str,
    seed: int,
    sync_dir: Path | None = None,
    sync_rel: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "arm": arm,
        "preset": preset,
        "seed": seed,
        "cfg": raw_model.cfg.to_dict(),
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "train_loader": train_loader_state,
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    if sync_dir is not None and sync_rel is not None:
        dst = sync_dir / sync_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _append_jsonl(path: Path, row: dict, sync_dir: Path | None = None, sync_rel: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    if sync_dir is not None and sync_rel is not None:
        dst = sync_dir / sync_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)


def run_single_arm(
    arm: str,
    seed: int,
    args: argparse.Namespace,
    train_paths: list[Path] | None,
    val_paths: dict[str, Path] | None,
    device: torch.device,
) -> dict:
    # Always clear torch.compile cache between arms so multi-arm sessions never hit the 8-recompile cap.
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    overrides = {"m4_backend": args.m4_backend}
    if args.context_len is not None:
        overrides["context_len"] = args.context_len
    cfg = GPTConfig.from_preset(args.preset, arm, **overrides)

    micro_batch = args.micro_batch
    tokens_per_micro = micro_batch * cfg.context_len
    if args.tokens_per_step % tokens_per_micro != 0:
        raise ValueError(
            f"tokens_per_step={args.tokens_per_step} must be divisible by micro_batch*ctx={tokens_per_micro}"
        )
    grad_accum = args.tokens_per_step // tokens_per_micro
    total_steps = max(1, args.total_tokens // args.tokens_per_step)
    val_batches = max(1, args.val_tokens // tokens_per_micro)

    out_dir = Path(args.out_dir)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    run_id = f"{args.preset}_{arm}_s{seed}"
    ckpt_dir = out_dir / "models" / run_id
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"
    steps_log = out_dir / f"steps_{run_id}.jsonl"

    raw_model = CliffordGPT(cfg).to(device)
    total_params, non_emb_params = raw_model.count_params()
    optimizer = raw_model.configure_optimizers(
        lr=args.lr,
        weight_decay=args.wd,
        betas=(0.9, 0.95),
        device_type=device.type,
    )

    if args.synthetic:
        train_loader: ShardDataLoader | SyntheticDataLoader = SyntheticDataLoader(
            cfg.vocab_size, micro_batch, cfg.context_len, seed=seed
        )
        val_loaders: dict[str, ShardDataLoader | SyntheticDataLoader] = {
            "val": SyntheticDataLoader(cfg.vocab_size, micro_batch, cfg.context_len, seed=seed + 9999)
        }
    else:
        assert train_paths is not None and val_paths is not None
        train_loader = ShardDataLoader(train_paths, micro_batch, cfg.context_len)
        val_loaders = {name: ShardDataLoader([p], micro_batch, cfg.context_len) for name, p in val_paths.items()}

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    curve: dict[str, float] = {}
    restored_best_dom: dict[str, float] = {}
    restored_last_dom: dict[str, float] = {}

    if args.resume and latest_ckpt.exists():
        print(f"[{run_id}] Resuming from {latest_ckpt}", flush=True)
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt["best_val_loss"])
        train_loader.load_state_dict(ckpt["train_loader"])
        for row in _load_jsonl(steps_log):
            if "val_loss" in row:
                curve[str(row["tokens_seen"])] = float(row["val_loss"])
                if "domain_val_loss" in row:
                    restored_last_dom = dict(row["domain_val_loss"])
                    if abs(float(row["val_loss"]) - best_val_loss) <= 1e-4 or not restored_best_dom:
                        restored_best_dom = dict(row["domain_val_loss"])

    autocast_dtype: torch.dtype | None = None
    use_scaler = False
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            autocast_dtype = torch.bfloat16
        else:
            autocast_dtype = torch.float16
            use_scaler = True
    elif device.type == "mps":
        autocast_dtype = torch.bfloat16

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        model = torch.compile(raw_model)

    end_step = (
        min(total_steps, start_step + args.max_steps_this_run)
        if getattr(args, "max_steps_this_run", None)
        else total_steps
    )
    print(
        f"[{run_id}] params={total_params:,} (non_emb={non_emb_params:,}) "
        f"steps={start_step}->{end_step}/{total_steps} ({args.total_tokens / 1e6:.1f}M toks) "
        f"B={micro_batch}x{grad_accum}x{cfg.context_len}={args.tokens_per_step:,} tok/step "
        f"dtype={autocast_dtype} compile={args.compile and device.type == 'cuda'}",
        flush=True,
    )

    t_run_start = time.perf_counter()
    measured_tokens = 0
    measured_time = 0.0
    last_val_loss = best_val_loss
    last_val_ppl = math.exp(min(best_val_loss, 20.0)) if math.isfinite(best_val_loss) else float("inf")
    last_domain_losses: dict[str, float] = restored_last_dom
    best_domain_losses: dict[str, float] = restored_best_dom
    domain_weights = {"prose": 0.30, "code": 0.35, "math": 0.35}

    model.train()
    for step in range(start_step, end_step):
        lr = cosine_lr(step, total_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t_step = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0

        for _ in range(grad_accum):
            x, y = train_loader.next_batch(device)
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    _, loss = model(x, y)
                    scaled_loss = loss / grad_accum
            else:
                _, loss = model(x, y)
                scaled_loss = loss / grad_accum
            loss_accum += float(loss.item()) / grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip))
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t_step

        step_num = step + 1
        tokens_seen += args.tokens_per_step
        # Skip the very first compiled step when computing steady-state tok/s.
        if step > start_step or total_steps <= 2:
            measured_tokens += args.tokens_per_step
            measured_time += dt
        tok_s = args.tokens_per_step / max(dt, 1e-6)

        is_eval = (step_num % args.eval_every == 0) or (step_num == end_step) or (step_num == total_steps)
        is_log = is_eval or (step_num % args.log_every == 0) or (step_num == 1)

        if is_eval:
            if len(val_loaders) == 1:
                only_loader = next(iter(val_loaders.values()))
                val_loss, val_ppl = evaluate_val(model, only_loader, val_batches, device, autocast_dtype)
                dom_losses: dict[str, float] = {}
            else:
                dom_losses = {}
                for dname, dloader in val_loaders.items():
                    dl, _ = evaluate_val(model, dloader, val_batches, device, autocast_dtype)
                    dom_losses[dname] = round(dl, 5)
                val_loss = sum(domain_weights.get(k, 1.0 / len(dom_losses)) * v for k, v in dom_losses.items())
                val_ppl = math.exp(min(val_loss, 20.0))
                last_domain_losses = dom_losses
            last_val_loss, last_val_ppl = val_loss, val_ppl
            curve[str(tokens_seen)] = round(val_loss, 5)
            gate_info = raw_model.head_gate_summary()
            row = {
                "step": step_num,
                "tokens_seen": tokens_seen,
                "train_loss": round(loss_accum, 5),
                "val_loss": round(val_loss, 5),
                "val_ppl": round(val_ppl, 3),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tok_per_s": round(tok_s, 1),
                "elapsed_s": round(time.perf_counter() - t_run_start, 1),
            }
            if dom_losses:
                row["domain_val_loss"] = dom_losses
            if gate_info is not None:
                row["gate_mean"] = gate_info["mean"]
                row["gate_min"] = gate_info["min"]
                row["gate_max"] = gate_info["max"]
                row["gate_per_layer"] = gate_info["per_layer_mean"]
            _append_jsonl(steps_log, row, sync_dir=sync_dir, sync_rel=steps_log.name)

            dom_str = (
                " [" + " ".join(f"{k}={v:.4f}" for k, v in dom_losses.items()) + "]"
                if dom_losses
                else ""
            )
            if gate_info is not None and gate_info.get("kind") == "hybrid3":
                gate_str = (
                    f" w=(c:{gate_info['mean_copy']:.3f} d:{gate_info['mean_diag']:.3f} "
                    f"s:{gate_info['mean_sta']:.3f}[{gate_info['min']:.3f}..{gate_info['max']:.3f}])"
                )
            elif gate_info:
                gate_str = f" g={gate_info['mean']:.3f}[{gate_info['min']:.3f}..{gate_info['max']:.3f}]"
            else:
                gate_str = ""
            print(
                f"  [{run_id}] step {step_num:5d}/{total_steps} | {tokens_seen / 1e6:7.1f}M tok | "
                f"train {loss_accum:.4f} | val {val_loss:.4f} (ppl {val_ppl:.2f}){dom_str} | "
                f"{tok_s / 1e3:6.1f}K tok/s | gn {grad_norm:.2f}{gate_str}",
                flush=True,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_domain_losses = dict(dom_losses)
                if not args.no_save:
                    _save_eval_checkpoint(
                        best_ckpt,
                        raw_model,
                        step_num,
                        tokens_seen,
                        best_val_loss,
                        arm,
                        args.preset,
                        seed,
                        sync_dir=sync_dir,
                        sync_rel=f"models/{run_id}/best.pt",
                    )
        elif is_log:
            print(
                f"  [{run_id}] step {step_num:5d}/{total_steps} | {tokens_seen / 1e6:7.1f}M tok | "
                f"train {loss_accum:.4f} | {tok_s / 1e3:6.1f}K tok/s | gn {grad_norm:.2f}",
                flush=True,
            )

        if not args.no_save and ((step_num % args.save_every == 0) or (step_num == end_step) or (step_num == total_steps)):
            _save_checkpoint(
                latest_ckpt,
                raw_model,
                optimizer,
                step_num,
                tokens_seen,
                best_val_loss,
                train_loader.state_dict(),
                arm,
                args.preset,
                seed,
                sync_dir=sync_dir,
                sync_rel=f"models/{run_id}/latest.pt",
            )

    if end_step < total_steps:
        print(
            f"[{run_id}] Chunk paused cleanly at step {end_step}/{total_steps} "
            f"({tokens_seen / 1e6:.1f}M / {args.total_tokens / 1e6:.1f}M toks); saved {latest_ckpt}",
            flush=True,
        )
        return None

    # Clean up bulky optimizer state once run completes cleanly (compact bf16 best.pt remains).
    if not args.keep_latest and latest_ckpt.exists() and best_ckpt.exists():
        latest_ckpt.unlink()

    steady_tok_s = measured_tokens / max(measured_time, 1e-6)
    summary = {
        "run_id": run_id,
        "preset": args.preset,
        "arm": arm,
        "seed": seed,
        "params_total": total_params,
        "params_non_emb": non_emb_params,
        "total_tokens": tokens_seen,
        "steps": total_steps,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 3),
        "final_val_loss": round(last_val_loss, 5),
        "final_val_ppl": round(last_val_ppl, 3),
        "best_domain_val_loss": best_domain_losses or None,
        "final_domain_val_loss": last_domain_losses or None,
        "data_mode": args.data_mode,
        "val_tokens": val_batches * tokens_per_micro,
        "tok_per_s": round(steady_tok_s, 1),
        "wall_s": round(time.perf_counter() - t_run_start, 1),
        "m4_backend": args.m4_backend,
        "curve": curve,
        "gate_summary": raw_model.head_gate_summary(),
        "cfg": cfg.to_dict(),
    }
    _append_jsonl(out_dir / "runs.jsonl", summary, sync_dir=sync_dir, sync_rel="runs.jsonl")
    return summary


def write_report(out_dir: Path, rows: list[dict], sync_dir: Path | None = None) -> Path:
    """Write a concise markdown comparison report from ``runs.jsonl``."""
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arm[r["arm"]].append(r)

    def _fmt_ms(vals: list[float], prec: int = 4) -> str:
        m = statistics.mean(vals)
        if len(vals) < 2:
            return f"{m:.{prec}f}"
        s = statistics.stdev(vals)
        return f"{m:.{prec}f} ± {s:.{prec}f}"

    has_domains = any(r.get("best_domain_val_loss") for r in rows)
    dataset_label = (
        "30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+"
        if has_domains
        else f"`{HF_DATASET_REPO}`"
    )
    lines = [
        f"# GPT Scale-Up Report ({rows[0]['preset'].upper() if rows else ''})",
        "",
        f"- Dataset: {dataset_label} (GPT-2 BPE, `vocab=50,304`, `ctx={rows[0]['cfg']['context_len'] if rows else 1024}`)",
        f"- Total runs logged: `{len(rows)}`",
        "",
        "## Summary (mean ± std across seeds)",
    ]
    if has_domains:
        lines += [
            "| Arm | Params (Non-Emb) | Best Mix Loss | Val Prose | Val Code | Val Math | Steady Tok/s | Wall Time (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines += [
            "| Arm | Params (Non-Emb) | Best Val Loss | Best Val PPL | Final Val Loss | Steady Tok/s | Wall Time (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    for arm, arm_rows in by_arm.items():
        p_tot = arm_rows[0]["params_total"]
        p_ne = arm_rows[0]["params_non_emb"]
        b_loss = _fmt_ms([r["best_val_loss"] for r in arm_rows], 4)
        b_ppl = _fmt_ms([r["best_val_ppl"] for r in arm_rows], 2)
        f_loss = _fmt_ms([r["final_val_loss"] for r in arm_rows], 4)
        tps = statistics.mean(r["tok_per_s"] for r in arm_rows)
        ws = statistics.mean(r["wall_s"] for r in arm_rows)
        if has_domains:
            d_prose = _fmt_ms([r["best_domain_val_loss"]["prose"] for r in arm_rows if r.get("best_domain_val_loss")], 4)
            d_code = _fmt_ms([r["best_domain_val_loss"]["code"] for r in arm_rows if r.get("best_domain_val_loss")], 4)
            d_math = _fmt_ms([r["best_domain_val_loss"]["math"] for r in arm_rows if r.get("best_domain_val_loss")], 4)
            lines.append(
                f"| `{arm}` | {p_tot:,} ({p_ne:,}) | **{b_loss}** | {d_prose} | **{d_code}** | **{d_math}** | {tps:,.0f} | {ws:.1f} |"
            )
        else:
            lines.append(
                f"| `{arm}` | {p_tot:,} ({p_ne:,}) | **{b_loss}** | **{b_ppl}** | {f_loss} | {tps:,.0f} | {ws:.1f} |"
            )

    # Sample-efficiency curve at shared token milestones
    all_tok_keys = sorted({int(k) for r in rows for k in r.get("curve", {}).keys()})
    if all_tok_keys:
        # Pick up to 8 evenly spaced milestones including final.
        if len(all_tok_keys) > 8:
            idxs = np.linspace(0, len(all_tok_keys) - 1, 8, dtype=int).tolist()
            milestones = [all_tok_keys[i] for i in sorted(set(idxs))]
        else:
            milestones = all_tok_keys
        lines += ["", "## Validation Loss vs. Tokens Seen"]
        hdr = "| Arm | " + " | ".join(f"{m / 1e6:.0f}M" for m in milestones) + " |"
        sep = "| :--- | " + " | ".join("---:" for _ in milestones) + " |"
        lines += [hdr, sep]
        for arm, arm_rows in by_arm.items():
            cells = []
            for m in milestones:
                vals = [r["curve"][str(m)] for r in arm_rows if str(m) in r.get("curve", {})]
                cells.append(_fmt_ms(vals, 4) if vals else "-")
            lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    # Learned static head-gate summary
    gated_rows = [r for r in rows if r.get("gate_summary")]
    if gated_rows:
        lines += ["", "## Learned Attention Head Gates (`g_h` / 3-Way Simplex)"]
        lines += ["| Arm (Seed) | Summary | Min | Max | Per-Layer Mean |"]
        lines += ["| :--- | :--- | ---: | ---: | :--- |"]
        for r in gated_rows:
            gs = r["gate_summary"]
            if gs.get("kind") == "hybrid3":
                summ = f"copy `{gs['mean_copy']:.3f}` · diag `{gs['mean_diag']:.3f}` · sta `{gs['mean_sta']:.3f}`"
                pl = ", ".join(f"({t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f})" for t in gs["per_layer_simplex"])
            else:
                summ = f"mean `{gs['mean']:.4f}`"
                pl = ", ".join(f"{v:.3f}" for v in gs["per_layer_mean"])
            lines.append(f"| `{r['arm']}` (s{r['seed']}) | {summ} | {gs['min']:.4f} | {gs['max']:.4f} | `{pl}` |")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    if sync_dir is not None:
        dst = sync_dir / "report.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_path, dst)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(GPT_PRESETS), default="50m")
    p.add_argument("--arms", default="std-swiglu,diag-swiglu,sta-swiglu,sta-full")
    p.add_argument("--seeds", default="1")
    p.add_argument("--total-tokens", type=int, default=1_000_000_000)
    p.add_argument("--tokens-per-step", type=int, default=262_144)
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--context-len", type=int, default=None)
    p.add_argument("--val-tokens", type=int, default=2_621_440)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument(
        "--max-steps-this-run",
        type=int,
        default=None,
        help="Optional chunk cap: pause cleanly after this many steps (keeping latest.pt for resume)",
    )
    p.add_argument("--m4-backend", choices=("unrolled", "bmm", "triton"), default="unrolled")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--keep-latest", action="store_true", help="Keep latest.pt optimizer checkpoint after completion")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic random tokens (offline smoke/bench mode)")
    p.add_argument("--data-mode", choices=("fineweb", "codemath"), default="fineweb")
    p.add_argument("--max-shards", type=int, default=None, help="Cap number of FineWeb-Edu train shards downloaded")
    p.add_argument("--data-dir", default="data/finewebedu10B")
    p.add_argument("--out-dir", default="results/phase5_fineweb_50m")
    p.add_argument("--sync-dir", default=None, help="Optional persistent mirror directory (e.g. Google Drive)")
    p.add_argument("--device", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in GPT_ARMS:
            raise SystemExit(f"Unknown arm {a!r}; choose from {sorted(GPT_ARMS)}")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device(args.device or pick_device())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None

    train_paths: list[Path] | None = None
    val_paths: dict[str, Path] | None = None
    if not args.synthetic:
        if args.data_mode == "codemath":
            from .mix_shards import ensure_codemath_shards

            train_paths, val_paths = ensure_codemath_shards(Path(args.data_dir), total_tokens=args.total_tokens)
            print(
                f"Using {len(train_paths)} Code+Math+Prose train shards + val={list(val_paths.keys())}",
                flush=True,
            )
        else:
            train_paths, val_path = ensure_fineweb_shards(
                Path(args.data_dir), total_tokens=args.total_tokens, max_shards=args.max_shards
            )
            val_paths = {"val": val_path}
            print(f"Using {len(train_paths)} FineWeb-Edu train shards + {val_path.name}", flush=True)

    existing_rows = _load_jsonl(out_dir / "runs.jsonl")
    done_keys = {(r["preset"], r["arm"], r["seed"], r["total_tokens"]) for r in existing_rows}

    for seed in seeds:
        for arm in arms:
            key = (args.preset, arm, seed, args.total_tokens)
            if args.resume and key in done_keys:
                print(f"[skip] {args.preset}_{arm}_s{seed} already completed ({args.total_tokens:,} tokens)", flush=True)
                continue
            row = run_single_arm(arm, seed, args, train_paths, val_paths, device)
            if row is not None:
                existing_rows.append(row)
                done_keys.add(key)
                report = write_report(out_dir, existing_rows, sync_dir=sync_dir)
                print(f"Updated report -> {report}", flush=True)


if __name__ == "__main__":
    main()
