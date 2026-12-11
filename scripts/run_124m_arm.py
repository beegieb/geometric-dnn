#!/usr/bin/env python3
"""Resilient chunked runner for one 124M x 2.5B Code+Math+Prose arm on Colab.

Runs a single arm in safe ~6-7h chunks (default 2,400 steps/chunk out of 9,536 total steps)
so Colab websocket/session timeouts never lose training progress:
  - Chunk 1 creates a session (--gpu A100,L4 --keep), builds the 2.5B shards once,
    trains 2,400 steps, and downloads latest.pt + best.pt + steps_*.jsonl locally.
  - Subsequent chunks reuse the live session (--reuse-session --keep) for instant resume
    without re-tokenizing shards. If the VM died/reclaimed between chunks, it automatically
    provisions a fresh VM with --upload-checkpoints and resumes from the local latest.pt.
  - Once runs.jsonl records completion, it stops the Colab VM cleanly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def is_arm_done(out_dir: Path, arm: str, seed: int) -> bool:
    p = out_dir / "runs.jsonl"
    if not p.exists():
        return False
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("arm") == arm and int(row.get("seed", 0)) == seed:
            return True
    return False


def stop_session(session: str) -> None:
    subprocess.run(["colab", "stop", "-s", session], check=False)


def run_chunk(args: argparse.Namespace, session: str, reuse: bool, upload_ckpts: bool) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "colab.py"),
        "gpt",
        "--gpu",
        args.gpu,
        "--session",
        session,
        "--keep",
        "--name",
        args.name,
        "--preset",
        "124m",
        "--arms",
        args.arm,
        "--seeds",
        str(args.seed),
        "--data-mode",
        "codemath",
        "--total-tokens",
        str(args.total_tokens),
        "--tokens-per-step",
        str(args.tokens_per_step),
        "--micro-batch",
        str(args.micro_batch),
        "--val-tokens",
        str(args.val_tokens),
        "--lr",
        str(args.lr),
        "--min-lr",
        str(args.min_lr),
        "--warmup-steps",
        str(args.warmup_steps),
        "--wd",
        str(args.wd),
        "--eval-every",
        str(args.eval_every),
        "--log-every",
        str(args.log_every),
        "--save-every",
        str(args.save_every),
        "--max-steps-this-run",
        str(args.chunk_steps),
        "--compile",
        "--download-models",
        "--exec-timeout",
        str(args.exec_timeout),
    ]
    if reuse:
        cmd.append("--reuse-session")
    if upload_ckpts:
        cmd.append("--upload-checkpoints")
    print(f"\n=== [{args.arm}] chunk launch (session={session}, reuse={reuse}, upload_ckpts={upload_ckpts}) ===", flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--name", required=True, help="Relative subfolder under results/, e.g. phase6_codemath_124m/std-swiglu")
    p.add_argument("--gpu", default="A100,L4")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-tokens", type=int, default=2_500_000_000)
    p.add_argument("--tokens-per-step", type=int, default=262_144)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--val-tokens", type=int, default=1_310_720)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=400)
    p.add_argument("--chunk-steps", type=int, default=2400)
    p.add_argument("--exec-timeout", type=int, default=36000)
    p.add_argument("--max-attempts", type=int, default=12)
    p.add_argument("--reuse-existing", action="store_true", help="Attach immediately to an already-running Colab session")
    args = p.parse_args()

    out_dir = ROOT / "results" / args.name
    session = args.session
    have_live_session = bool(args.reuse_existing)

    try:
        for attempt in range(1, args.max_attempts + 1):
            if is_arm_done(out_dir, args.arm, args.seed):
                print(f"[{args.arm}] Completed cleanly!", flush=True)
                return

            has_local_ckpt = (out_dir / "models" / f"124m_{args.arm}_s{args.seed}" / "latest.pt").exists()
            rc = run_chunk(
                args,
                session=session,
                reuse=have_live_session,
                upload_ckpts=(not have_live_session) and has_local_ckpt,
            )
            if rc == 0:
                have_live_session = True
                if is_arm_done(out_dir, args.arm, args.seed):
                    print(f"[{args.arm}] Completed cleanly on attempt {attempt}!", flush=True)
                    return
            else:
                print(
                    f"[{args.arm}] Chunk attempt {attempt} exited with rc={rc}; "
                    f"will stop old session and recover on a fresh VM from local checkpoint.",
                    flush=True,
                )
                stop_session(session)
                have_live_session = False
                session = f"{args.session}-r{attempt}"
                time.sleep(15)
        raise SystemExit(f"[{args.arm}] Exhausted {args.max_attempts} attempts without completing.")
    finally:
        print(f"[{args.arm}] Cleaning up Colab session '{session}'...", flush=True)
        stop_session(session)


if __name__ == "__main__":
    main()
