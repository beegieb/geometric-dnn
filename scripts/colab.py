"""Run tests, kernel benchmarks, and experiments on Google Colab GPUs via google-colab-cli.

Prerequisite (one-time setup):
    uv tool install google-colab-cli

Examples:
    # Run pytest + CUDA kernel benchmark on a Colab T4 (auto-stops VM when done)
    uv run python scripts/colab.py suite --gpu T4

    # Probe single-run speed and multi-worker scaling on a Colab L4
    uv run python scripts/colab.py probe --gpu L4 --arms relu,square,gsquare --workers-list 1,4,8

    # Run Experiment 1 on a Colab L4 and download results locally
    uv run python scripts/colab.py exp1 --gpu L4 --name modadd --arms relu,square,gsquare --workers 8

    # Run Experiment 1b fraction sweep across tasks
    uv run python scripts/colab.py fraction --gpu L4 --arms square,relu,gsquare,scrambled --tasks modadd,s5 --workers 8

    # Keep a warm session across iterations (pass --session + --keep, then stop manually with `colab stop -s dev`)
    uv run python scripts/colab.py probe --gpu L4 --session dev --keep
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE_ROOT = "/content/geometric-dnn"
BUNDLE_INCLUDES = ("pyproject.toml", "src/gdnn", "tests", "bench", "scripts")
VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
_PROVISION_LOCK = threading.Lock()


def parse_gpus(spec: str) -> list[str]:
    gpus = [g.strip().upper() for g in spec.split(",") if g.strip()]
    bad = [g for g in gpus if g not in VALID_GPUS]
    if not gpus or bad:
        raise SystemExit(f"invalid --gpu value(s) {bad or spec!r}; choose from {', '.join(VALID_GPUS)}")
    return gpus


def require_colab_cli() -> str:
    exe = shutil.which("colab")
    if exe is None:
        raise SystemExit(
            "google-colab-cli (`colab`) is not installed or not on PATH.\n"
            "Install it with:\n"
            "    uv tool install google-colab-cli\n"
            "Then re-run this command (the first `colab new` opens Google OAuth in your browser)."
        )
    return exe


def make_code_bundle(dest: Path, root: Path = ROOT) -> Path:
    """Create a small .tar.gz containing only source code, tests, and benchmarks."""
    def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith(".pyc") or info.name.endswith(".DS_Store"):
            return None
        return info

    with tarfile.open(dest, "w:gz") as tar:
        for rel in BUNDLE_INCLUDES:
            src = root / rel
            if src.exists():
                tar.add(src, arcname=rel, filter=_filter)
    return dest


def make_results_bundle(
    dest: Path, results_root: Path, subpaths: list[Path], include_checkpoints: bool = False
) -> Path | None:
    """Bundle existing local JSONL files (and optionally latest.pt checkpoints) so remote runs resume cleanly."""
    files: list[Path] = []
    for sub in subpaths:
        if sub.is_dir():
            files.extend(p for p in sub.rglob("*.jsonl") if p.is_file())
            if include_checkpoints:
                # Only upload latest.pt (skip best.pt to save ~300 MB; best.pt is already backed up locally).
                files.extend(p for p in sub.rglob("latest.pt") if p.is_file())
        elif sub.is_file():
            files.append(sub)
    if not files:
        return None
    # Uncompressed tar when bundling large .pt checkpoints (instant pack/unpack; floats don't compress).
    mode = "w" if include_checkpoints else "w:gz"
    with tarfile.open(dest, mode) as tar:
        for f in sorted(set(files)):
            tar.add(f, arcname=str(f.relative_to(results_root)))
    return dest


def _upload_file_chunked(
    colab_config: str | None,
    session: str,
    local_path: Path,
    remote_path: str,
    tmp_dir: Path,
    chunk_mb: int = 20,
    dry_run: bool = False,
) -> int:
    """Upload a file to Colab, automatically splitting >chunk_mb files into 20 MB parts to avoid proxy SSL EOF limits."""
    chunk_bytes = chunk_mb * 1024 * 1024
    size = local_path.stat().st_size if local_path.exists() else 0
    if dry_run or size <= chunk_bytes:
        _run_cmd(_colab_cmd(colab_config, "upload", "-s", session, str(local_path), remote_path), dry_run=dry_run)
        return 0

    n_parts = (size + chunk_bytes - 1) // chunk_bytes
    print(f"Uploading {local_path.name} ({size / (1024 * 1024):.1f} MB) in {n_parts} x {chunk_mb} MB chunks...", flush=True)
    with local_path.open("rb") as src:
        for i in range(n_parts):
            data = src.read(chunk_bytes)
            part_local = tmp_dir / f"{local_path.name}.part{i:03d}"
            part_local.write_bytes(data)
            part_remote = f"{remote_path}.part{i:03d}"
            last_exc: SystemExit | None = None
            for attempt in range(1, 4):
                try:
                    _run_cmd(_colab_cmd(colab_config, "upload", "-s", session, str(part_local), part_remote))
                    last_exc = None
                    break
                except SystemExit as exc:
                    last_exc = exc
                    print(f"  chunk {i + 1}/{n_parts} retry {attempt}/3...", flush=True)
                    time.sleep(3)
            part_local.unlink(missing_ok=True)
            if last_exc is not None:
                raise last_exc
            if (i + 1) % 10 == 0 or (i + 1) == n_parts:
                print(f"  uploaded {i + 1}/{n_parts} chunks", flush=True)
    return n_parts


def _run_cmd(
    cmd: list[str],
    stdin_text: str | None = None,
    dry_run: bool = False,
    extra_env: dict[str, str] | None = None,
) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"$ {printable}", flush=True)
    if dry_run:
        if stdin_text:
            print(f"--- remote python ---\n{stdin_text.strip()}\n---", flush=True)
        return
    env = {**os.environ, **extra_env} if extra_env else None
    done = subprocess.run(cmd, input=stdin_text, text=True, env=env)
    if done.returncode != 0:
        raise SystemExit(f"command exited with status {done.returncode}: {printable}")


def remote_bootstrap_script(has_existing_results: bool, resume_parts: int = 0) -> str:
    """Python snippet executed on Colab to unpack the uploaded code (and optional resume logs/checkpoints)."""
    return f"""
import os, pathlib, shutil, tarfile, torch

root = pathlib.Path({REMOTE_ROOT!r})
root.mkdir(parents=True, exist_ok=True)
for sub in ("src", "tests", "bench", "scripts"):
    target = root / sub
    if target.exists():
        shutil.rmtree(target)
with tarfile.open("/content/gdnn_code.tar.gz", "r:*") as tar:
    tar.extractall(root, filter="data")

if {resume_parts} > 0:
    dst = pathlib.Path("/content/gdnn_resume.tar.gz")
    with dst.open("wb") as out_f:
        for i in range({resume_parts}):
            part = pathlib.Path(f"/content/gdnn_resume.tar.gz.part{{i:03d}}")
            with part.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
            part.unlink(missing_ok=True)

if {has_existing_results!r} and pathlib.Path("/content/gdnn_resume.tar.gz").exists():
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/content/gdnn_resume.tar.gz", "r:*") as tar:
        tar.extractall(res_dir, filter="data")
    pathlib.Path("/content/gdnn_resume.tar.gz").unlink(missing_ok=True)

gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Colab ready: torch={{torch.__version__}} cuda={{torch.version.cuda}} device={{gpu}}", flush=True)
"""


def remote_exec_commands_script(
    commands: list[list[str]],
    pack_results: bool = False,
    include_models: bool = False,
    stream_to_stdout: bool = False,
) -> str:
    """Python snippet executed on Colab to run commands and pack results in the same session."""
    pack_snippet = (
        f"""
    res_dir = pathlib.Path({REMOTE_ROOT!r}) / "results"
    archive = pathlib.Path("/content/gdnn_results.tar.gz")
    if archive.exists():
        archive.unlink()
    count = 0
    with tarfile.open(archive, "w:gz") as tar:
        if res_dir.exists():
            for p in sorted(res_dir.rglob("*")):
                if not p.is_file() or p.suffix == ".tmp":
                    continue
                if not {include_models!r} and p.suffix == ".pt":
                    continue
                tar.add(p, arcname=str(p.relative_to(res_dir)))
                count += 1
    size_kb = archive.stat().st_size / 1024 if archive.exists() else 0
    print(f"Packed {{count}} result files ({{size_kb:.1f}} KB) -> {{archive}}", flush=True)
"""
        if pack_results
        else "    pass\n"
    )
    if stream_to_stdout:
        run_block = f"""
        proc = subprocess.Popen(
            cmd,
            cwd={REMOTE_ROOT!r},
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        code = proc.wait()
        if code != 0:
            exit_code = code
            break
"""
        exit_block = """
if exit_code != 0:
    raise RuntimeError(f"remote command exited with status {exit_code}")
"""
    else:
        run_block = f"""
        done = subprocess.run(cmd, cwd={REMOTE_ROOT!r}, env=env)
        if done.returncode != 0:
            exit_code = done.returncode
            break
"""
        exit_block = """
if exit_code != 0:
    sys.exit(exit_code)
"""
    return f"""
import os, pathlib, subprocess, sys, tarfile

env = {{**os.environ, "PYTHONPATH": "{REMOTE_ROOT}/src", "PYTHONUNBUFFERED": "1"}}
commands = {json.dumps(commands)}
exit_code = 0
try:
    for cmd in commands:
        print(f"=== running: {{' '.join(cmd)}} ===", flush=True)
{run_block}
finally:
{pack_snippet}
{exit_block}
"""


def remote_pack_results_script(include_models: bool) -> str:
    """Python snippet executed on Colab to pack remote results into a single tarball for download."""
    return f"""
import pathlib, tarfile

res_dir = pathlib.Path({REMOTE_ROOT!r}) / "results"
archive = pathlib.Path("/content/gdnn_results.tar.gz")
if archive.exists():
    archive.unlink()
count = 0
with tarfile.open(archive, "w:gz") as tar:
    if res_dir.exists():
        for p in sorted(res_dir.rglob("*")):
            if not p.is_file() or p.suffix == ".tmp":
                continue
            if not {include_models!r} and p.suffix == ".pt":
                continue
            tar.add(p, arcname=str(p.relative_to(res_dir)))
            count += 1
size_kb = archive.stat().st_size / 1024 if archive.exists() else 0
print(f"Packed {{count}} result files ({{size_kb:.1f}} KB) -> {{archive}}", flush=True)
"""


def build_remote_commands(args: argparse.Namespace) -> tuple[list[list[str]], list[Path]]:
    """Return (commands to run inside Colab, local result subpaths to upload for resume)."""
    results_root = ROOT / "results"
    if args.command == "suite":
        cmds = [
            ["python3", "-m", "pytest", "-q", "tests"],
            ["python3", "bench/kernels.py", "--device", "cuda", "--budget-gb", str(args.budget_gb)],
        ]
        return cmds, []

    if args.command == "probe":
        cmd = [
            "python3",
            "-m",
            "gdnn.experiments.runner",
            "probe",
            "--arms",
            args.arms,
            "--generators",
            str(args.generators),
            "--steps",
            str(args.steps),
            "--device",
            "cuda",
        ]
        if args.workers_list:
            cmd += ["--workers-list", args.workers_list]
        if args.batch_list:
            cmd += ["--batch-list", args.batch_list]
        if args.compile:
            cmd += ["--compile"]
        return [cmd], []

    if args.command == "exp1":
        cmd = [
            "python3",
            "-m",
            "gdnn.experiments.runner",
            "exp1",
            "--name",
            args.name,
            "--results-dir",
            f"{REMOTE_ROOT}/results",
            "--arms",
            args.arms,
            "--generators",
            str(args.generators),
            "--steps",
            str(args.steps),
            "--lrs",
            args.lrs,
            "--wds",
            args.wds,
            "--task",
            args.task,
            "--train-fraction",
            str(args.train_fraction),
            "--device",
            "cuda",
        ]
        if args.workers is not None:
            cmd += ["--workers", str(args.workers)]
        if args.batch_models is not None:
            cmd += ["--batch-models", str(args.batch_models)]
        if args.compile:
            cmd += ["--compile"]
        if args.sync_dir:
            cmd += ["--sync-dir", args.sync_dir]
        return [cmd], [results_root / args.name]

    if args.command == "fraction":
        cmd = [
            "python3",
            "-m",
            "gdnn.experiments.runner",
            "fraction",
            "--results-dir",
            f"{REMOTE_ROOT}/results/fraction",
            "--arms",
            args.arms,
            "--tasks",
            args.tasks,
            "--generators",
            str(args.generators),
            "--steps",
            str(args.steps),
            "--budget-hours",
            str(args.budget_hours),
            "--device",
            "cuda",
        ]
        if args.workers is not None:
            cmd += ["--workers", str(args.workers)]
        if args.batch_models is not None:
            cmd += ["--batch-models", str(args.batch_models)]
        if args.compile:
            cmd += ["--compile"]
        if args.sync_dir:
            cmd += ["--sync-dir", args.sync_dir]
        return [cmd], [results_root / "fraction" / t for t in args.tasks.split(",")]

    if args.command == "tinystories":
        cmd = [
            "python3",
            "-m",
            "gdnn.experiments.tinystories_clifford",
            "--arms",
            args.arms,
            "--n",
            str(args.n),
            "--d-model",
            str(args.d_model),
            "--layers",
            str(args.layers),
            "--attn-heads",
            str(args.attn_heads),
            "--context-len",
            str(args.context_len),
            "--vocab-size",
            str(args.vocab_size),
            "--train-mb",
            str(args.train_mb),
            "--val-mb",
            str(args.val_mb),
            "--steps",
            str(args.steps),
            "--batch-size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--wd",
            str(args.wd),
            "--eval-every",
            str(args.eval_every),
            "--seeds",
            args.seeds,
            "--device",
            "cuda",
            "--out-dir",
            f"{REMOTE_ROOT}/results/{args.name}",
        ]
        if args.specs:
            cmd += ["--specs", args.specs]
        if args.compile:
            cmd.append("--compile")
        return [cmd], [results_root / args.name]

    if args.command == "m4bench":
        cmd = [
            "python3",
            "bench/m4_bench.py",
            "--device",
            "cuda",
            "--preset",
            args.preset,
            "--arms",
            args.arms,
            "--batch",
            str(args.batch),
            "--m4-backend",
            args.m4_backend,
            "--reps",
            str(args.reps),
        ]
        if args.ctx is not None:
            cmd += ["--ctx", str(args.ctx)]
        if not args.compile:
            cmd.append("--no-compile")
        return [cmd], []

    if args.command == "gpt":
        data_dir = "/content/codemath_mix" if args.data_mode == "codemath" else "/content/finewebedu10B"
        cmd = [
            "python3",
            "-m",
            "gdnn.experiments.fineweb_gpt",
            "--preset",
            args.preset,
            "--arms",
            args.arms,
            "--seeds",
            args.seeds,
            "--data-mode",
            args.data_mode,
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
            "--m4-backend",
            args.m4_backend,
            "--device",
            "cuda",
            "--data-dir",
            data_dir,
            "--out-dir",
            f"{REMOTE_ROOT}/results/{args.name}",
        ]
        if args.context_len is not None:
            cmd += ["--context-len", str(args.context_len)]
        if args.max_shards is not None:
            cmd += ["--max-shards", str(args.max_shards)]
        if getattr(args, "max_steps_this_run", None) is not None:
            cmd += ["--max-steps-this-run", str(args.max_steps_this_run)]
        if not args.compile:
            cmd.append("--no-compile")
        if args.synthetic:
            cmd.append("--synthetic")
        if args.sync_dir:
            cmd += ["--sync-dir", args.sync_dir]
        cmds = [cmd]
        if args.data_mode == "codemath":
            cmds = [
                ["python3", "-c", "import importlib.util, subprocess, sys; importlib.util.find_spec('tiktoken') or subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken'])"],
                cmd,
            ]
        return cmds, [results_root / args.name]

    raise ValueError(f"unknown command {args.command!r}")


def _colab_cmd(colab_config: str | None, *args: str) -> list[str]:
    prefix = ["colab", "--config", colab_config] if colab_config else ["colab"]
    return [*prefix, *args]


def shard_tasks(tasks: list[str], shards: int) -> list[list[str]]:
    """Distribute tasks round-robin across up to ``shards`` disjoint non-empty buckets."""
    k = max(1, min(shards, len(tasks)))
    buckets: list[list[str]] = [[] for _ in range(k)]
    for i, task in enumerate(tasks):
        buckets[i % k].append(task)
    return buckets


def run_on_colab(args: argparse.Namespace) -> None:
    if not args.dry_run:
        require_colab_cli()

    if args.command == "fraction" and getattr(args, "shards", 1) > 1:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        buckets = shard_tasks(tasks, args.shards)
        if len(buckets) > 1:
            if args.reuse_session:
                raise SystemExit("--shards > 1 cannot be combined with --reuse-session")
            _run_sharded_fraction(args, buckets)
            return

    commands, resume_paths = build_remote_commands(args)
    session = args.session or f"gdnn-{int(time.time())}"
    created_session = not args.reuse_session
    colab_config = getattr(args, "colab_config", None)

    with tempfile.TemporaryDirectory(prefix="gdnn-colab-") as tmp:
        tmp_dir = Path(tmp)
        code_bundle = make_code_bundle(tmp_dir / "gdnn_code.tar.gz")
        print(f"Code bundle: {code_bundle.stat().st_size / 1024:.1f} KB", flush=True)

        resume_bundle = (
            make_results_bundle(
                tmp_dir / "gdnn_resume.tar.gz",
                ROOT / "results",
                resume_paths,
                include_checkpoints=bool(getattr(args, "upload_checkpoints", False)),
            )
            if resume_paths and not args.no_resume
            else None
        )
        if resume_bundle:
            print(f"Resume logs bundle: {resume_bundle.stat().st_size / 1024:.1f} KB", flush=True)

        if created_session:
            gpus = parse_gpus(args.gpu)
            last_err: SystemExit | None = None
            with _PROVISION_LOCK:
                for gpu in gpus:
                    new_cmd = _colab_cmd(colab_config, "new", "--gpu", gpu, "-s", session)
                    if args.high_mem:
                        new_cmd.append("--high-mem")
                    # Fail fast on non-final fallback candidates instead of waiting minutes on 503 retries.
                    extra_env = {"COLAB_CLI_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "0"} if gpu != gpus[-1] else None
                    try:
                        _run_cmd(new_cmd, dry_run=args.dry_run, extra_env=extra_env)
                        last_err = None
                        break
                    except SystemExit as exc:
                        last_err = exc
                        if gpu != gpus[-1]:
                            print(f"GPU {gpu} unavailable, falling back to next candidate...", flush=True)
            if last_err is not None:
                raise last_err

        exec_succeeded = False
        try:
            _run_cmd(
                _colab_cmd(colab_config, "upload", "-s", session, str(code_bundle), "/content/gdnn_code.tar.gz"),
                dry_run=args.dry_run,
            )
            resume_parts = 0
            if resume_bundle is not None:
                resume_parts = _upload_file_chunked(
                    colab_config,
                    session,
                    resume_bundle,
                    "/content/gdnn_resume.tar.gz",
                    tmp_dir,
                    chunk_mb=20,
                    dry_run=args.dry_run,
                )
            t_exec = time.monotonic()
            try:
                _run_cmd(
                    _colab_cmd(colab_config, "ssh", "-s", session, "--", "python3", "-"),
                    stdin_text=remote_bootstrap_script(resume_bundle is not None, resume_parts=resume_parts)
                    + "\n"
                    + remote_exec_commands_script(
                        commands,
                        pack_results=bool(resume_paths),
                        include_models=args.download_models,
                        stream_to_stdout=False,
                    ),
                    dry_run=args.dry_run,
                )
                exec_succeeded = True
            except SystemExit as ssh_exc:
                # If colab ssh failed immediately (e.g. HTTP 403 on runtime proxy), fall back to colab exec.
                if args.dry_run or (time.monotonic() - t_exec) > 30:
                    raise
                print(f"colab ssh failed immediately ({ssh_exc}); falling back to colab exec...", flush=True)
                _run_cmd(
                    _colab_cmd(colab_config, "exec", "-s", session, "--timeout", str(args.exec_timeout)),
                    stdin_text=remote_bootstrap_script(resume_bundle is not None, resume_parts=resume_parts)
                    + "\n"
                    + remote_exec_commands_script(
                        commands,
                        pack_results=bool(resume_paths),
                        include_models=args.download_models,
                        stream_to_stdout=True,
                    ),
                    dry_run=args.dry_run,
                )
                exec_succeeded = True
        finally:
            if resume_paths:
                if not exec_succeeded and not args.dry_run:
                    try:
                        print("Remote exec interrupted; attempting to pack partial results before download...", flush=True)
                        _run_cmd(
                            _colab_cmd(colab_config, "exec", "-s", session, "--timeout", "180"),
                            stdin_text=remote_pack_results_script(args.download_models),
                            dry_run=False,
                        )
                    except SystemExit as pack_exc:
                        print(f"Warning: fallback result packing failed ({pack_exc})", flush=True)
                try:
                    downloaded = tmp_dir / "gdnn_results.tar.gz"
                    _run_cmd(
                        _colab_cmd(colab_config, "download", "-s", session, "/content/gdnn_results.tar.gz", str(downloaded)),
                        dry_run=args.dry_run,
                    )
                    if not args.dry_run and downloaded.exists():
                        out_dir = ROOT / "results"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with tarfile.open(downloaded, "r:*") as tar:
                            for member in tar.getmembers():
                                # Avoid shards clobbering each other's top-level summary.md; rebuilt after merge.
                                if getattr(args, "skip_summary_extract", False) and member.name == "fraction/summary.md":
                                    continue
                                tar.extract(member, out_dir, filter="data")
                        print(f"Synced remote results -> {out_dir}", flush=True)
                except SystemExit as exc:
                    print(f"Warning: could not download results ({exc})", flush=True)

            if not args.keep:
                with _PROVISION_LOCK:
                    _run_cmd(_colab_cmd(colab_config, "stop", "-s", session), dry_run=args.dry_run)
            else:
                print(f"Keeping Colab session {session!r} alive. Stop it later with: colab stop -s {session}", flush=True)


def _run_sharded_fraction(args: argparse.Namespace, buckets: list[list[str]]) -> None:
    """Fan out disjoint task buckets across parallel Colab VMs using distinct named sessions."""
    base_ts = int(time.time())
    print(f"Fanning out {sum(len(b) for b in buckets)} tasks across {len(buckets)} parallel Colab VMs:", flush=True)
    for i, bucket in enumerate(buckets):
        print(f"  shard {i}: {', '.join(bucket)}", flush=True)

    shard_args_list: list[argparse.Namespace] = []
    for i, bucket in enumerate(buckets):
        sa = copy.copy(args)
        sa.shards = 1
        sa.tasks = ",".join(bucket)
        sa.session = f"{args.session or f'gdnn-{base_ts}'}-s{i}"
        sa.skip_summary_extract = True
        shard_args_list.append(sa)

    errors: list[tuple[int, BaseException]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(buckets)) as pool:
        futs = {pool.submit(run_on_colab, sa): i for i, sa in enumerate(shard_args_list)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                fut.result()
            except BaseException as exc:
                errors.append((idx, exc))
                print(f"Shard {idx} ({','.join(buckets[idx])}) ended with error: {exc}", flush=True)

    if not args.dry_run:
        # Rebuild unified summary.md across all local tasks after every shard has synced.
        sys.path.insert(0, str(ROOT / "src"))
        from gdnn.experiments import fraction, modadd

        results = ROOT / "results" / "fraction"
        finished = {t: rows for t in modadd.TASKS if (rows := modadd.load(results / t / "final.jsonl"))}
        if finished:
            (results / "summary.md").write_text(fraction.summary(finished) + "\n")
            print(f"Rebuilt unified {results / 'summary.md'} across {len(finished)} tasks", flush=True)

    if errors:
        raise SystemExit(f"{len(errors)} of {len(buckets)} shards failed; re-run to resume remaining tasks")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--gpu",
        default="T4",
        help="Colab GPU type or comma-separated fallback list from T4,L4,G4,A100,H100 (default: T4)",
    )
    common.add_argument("--high-mem", action="store_true", help="request high-RAM Colab shape")
    common.add_argument("--session", help="Colab session name (default: ephemeral timestamped name)")
    common.add_argument("--reuse-session", action="store_true", help="attach to an already running --session")
    common.add_argument("--keep", action="store_true", help="keep the Colab session running after completion")
    common.add_argument("--no-resume", action="store_true", help="do not upload existing local JSONL logs")
    common.add_argument("--download-models", action="store_true", help="also download .pt checkpoints back locally")
    common.add_argument(
        "--exec-timeout",
        type=float,
        default=0,
        help="seconds of silent output before `colab exec` times out (default: 0 = no limit)",
    )
    common.add_argument("--dry-run", action="store_true", help="print commands and build bundle without calling colab")

    sub = parser.add_subparsers(dest="command", required=True)

    p_suite = sub.add_parser("suite", parents=[common], help="run pytest and CUDA kernel benchmark on Colab")
    p_suite.add_argument("--budget-gb", type=float, default=2.0)

    p_probe = sub.add_parser("probe", parents=[common], help="benchmark ms/step, workers, and batched scaling on Colab")
    p_probe.add_argument("--arms", default="relu,square,gsquare,scrambled")
    p_probe.add_argument("--generators", type=int, default=8)
    p_probe.add_argument("--steps", type=int, default=1000)
    p_probe.add_argument("--workers-list", default=None)
    p_probe.add_argument("--batch-list", default="1,8,16")
    p_probe.add_argument("--compile", action="store_true")

    p_exp1 = sub.add_parser("exp1", parents=[common], help="run Experiment 1's 3 stages on Colab")
    p_exp1.add_argument("--name", required=True)
    p_exp1.add_argument("--arms", required=True)
    p_exp1.add_argument("--generators", type=int, default=8)
    p_exp1.add_argument("--steps", type=int, default=10000)
    p_exp1.add_argument("--lrs", default="3e-3,1e-2,3e-2,1e-1,3e-1")
    p_exp1.add_argument("--wds", default="0.1,0.3,1,3,10")
    p_exp1.add_argument("--task", default="modadd")
    p_exp1.add_argument("--train-fraction", type=float, default=0.3)
    p_exp1.add_argument("--workers", type=int, default=None, help="fallback worker count when --batch-models 1")
    p_exp1.add_argument("--batch-models", type=int, default=None, help="models per GPU batch (default: auto)")
    p_exp1.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="use torch.compile (default: on)")
    p_exp1.add_argument("--sync-dir", help="optional remote path to mirror outputs (e.g. Drive path)")

    p_frac = sub.add_parser("fraction", parents=[common], help="run Experiment 1b fraction sweep on Colab")
    p_frac.add_argument("--arms", required=True)
    p_frac.add_argument("--tasks", default="modadd,s5")
    p_frac.add_argument("--generators", type=int, default=8)
    p_frac.add_argument("--steps", type=int, default=10000)
    p_frac.add_argument("--budget-hours", type=float, default=8.0)
    p_frac.add_argument("--workers", type=int, default=None, help="fallback worker count when --batch-models 1")
    p_frac.add_argument("--batch-models", type=int, default=None, help="models per GPU batch (default: auto)")
    p_frac.add_argument("--shards", type=int, default=1, help="parallel Colab VMs to fan tasks across (default: 1)")
    p_frac.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="use torch.compile (default: on)")
    p_frac.add_argument("--sync-dir", help="optional remote path to mirror outputs (e.g. Drive path)")

    p_ts = sub.add_parser("tinystories", parents=[common], help="run Phase 2B TinyStories Nano-LM sweep on Colab")
    p_ts.add_argument("--name", default="phase2_tinystories")
    p_ts.add_argument("--arms", default="dense-gelu,dense-swiglu,dense-geoglu,dense-sandwich,scrambled-geoglu")
    p_ts.add_argument("--specs", default=None, help="Optional arm@p:q specs for multi-signature sweeps")
    p_ts.add_argument("--n", type=int, default=3)
    p_ts.add_argument("--d-model", type=int, default=192)
    p_ts.add_argument("--layers", type=int, default=6)
    p_ts.add_argument("--attn-heads", type=int, default=6)
    p_ts.add_argument("--context-len", type=int, default=256)
    p_ts.add_argument("--vocab-size", type=int, default=2048)
    p_ts.add_argument("--train-mb", type=int, default=50)
    p_ts.add_argument("--val-mb", type=int, default=4)
    p_ts.add_argument("--steps", type=int, default=3000)
    p_ts.add_argument("--batch-size", type=int, default=64)
    p_ts.add_argument("--lr", type=float, default=1e-3)
    p_ts.add_argument("--wd", type=float, default=0.1)
    p_ts.add_argument("--eval-every", type=int, default=250)
    p_ts.add_argument("--seeds", default="1,2")
    p_ts.add_argument("--compile", action="store_true")

    p_m4 = sub.add_parser("m4bench", parents=[common], help="benchmark fused M4(R) Cl(3,1) kernels and GPT throughput")
    p_m4.add_argument("--preset", default="50m")
    p_m4.add_argument("--arms", default="std-swiglu,diag-swiglu,sta-swiglu,sta-full,sta-tok-swiglu")
    p_m4.add_argument("--batch", type=int, default=16)
    p_m4.add_argument("--ctx", type=int, default=None)
    p_m4.add_argument("--m4-backend", default="unrolled", choices=("unrolled", "bmm", "triton"))
    p_m4.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p_m4.add_argument("--reps", type=int, default=10)

    p_gpt = sub.add_parser("gpt", parents=[common], help="run FineWeb-Edu GPT-50M / 124M scale-up training on Colab")
    p_gpt.add_argument("--name", default="phase5_fineweb_50m")
    p_gpt.add_argument("--preset", default="50m")
    p_gpt.add_argument("--arms", default="std-swiglu,diag-swiglu,sta-swiglu,sta-full")
    p_gpt.add_argument("--seeds", default="1")
    p_gpt.add_argument("--total-tokens", type=int, default=1_000_000_000)
    p_gpt.add_argument("--tokens-per-step", type=int, default=262_144)
    p_gpt.add_argument("--micro-batch", type=int, default=32)
    p_gpt.add_argument("--context-len", type=int, default=None)
    p_gpt.add_argument("--val-tokens", type=int, default=2_621_440)
    p_gpt.add_argument("--lr", type=float, default=1e-3)
    p_gpt.add_argument("--min-lr", type=float, default=1e-4)
    p_gpt.add_argument("--warmup-steps", type=int, default=100)
    p_gpt.add_argument("--wd", type=float, default=0.1)
    p_gpt.add_argument("--eval-every", type=int, default=250)
    p_gpt.add_argument("--log-every", type=int, default=50)
    p_gpt.add_argument("--save-every", type=int, default=500)
    p_gpt.add_argument("--max-steps-this-run", type=int, default=None)
    p_gpt.add_argument("--upload-checkpoints", action="store_true", help="Include local .pt checkpoints in resume upload")
    p_gpt.add_argument("--m4-backend", default="unrolled", choices=("unrolled", "bmm", "triton"))
    p_gpt.add_argument("--data-mode", default="fineweb", choices=("fineweb", "codemath"))
    p_gpt.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p_gpt.add_argument("--max-shards", type=int, default=None)
    p_gpt.add_argument("--synthetic", action="store_true")
    p_gpt.add_argument("--sync-dir", default=None)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.reuse_session and not args.session:
        raise SystemExit("--reuse-session requires --session NAME")
    run_on_colab(args)


if __name__ == "__main__":
    main()
