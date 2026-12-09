"""Benchmark native M_4(R) Cl(3,1) kernels and full CliffordGPT 50M/124M training throughput.

Compares:
  1. Raw kernel fwd+bwd latency: old RealM4Kernel (blade space) vs. NativeM4 (bmm, unrolled, triton)
     in eager and torch.compile modes.
  2. End-to-end CliffordGPT training step (fwd+bwd) throughput (tok/s and % of std-swiglu baseline)
     across std-swiglu, diag-swiglu, sta-swiglu, sta-full, and sta-tok-swiglu.

Example:
    uv run python bench/m4_bench.py --preset 50m --batch 16 --ctx 1024
"""

from __future__ import annotations

import argparse
import time

import torch

from gdnn.algebra import pick_device
from gdnn.gpt import CliffordGPT, GPTConfig
from gdnn.kernels import RealM4Kernel
from gdnn.m4_fused import HAS_TRITON, m4_geo_gate, m4_mul


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench_fwd_bwd(fn, inputs: tuple[torch.Tensor, ...], device: torch.device, warmup: int = 5, reps: int = 20) -> float:
    for _ in range(warmup):
        for x in inputs:
            x.grad = None
        out = fn(*inputs)
        out.sum().backward()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        for x in inputs:
            x.grad = None
        out = fn(*inputs)
        out.sum().backward()
    sync(device)
    return (time.perf_counter() - t0) / reps * 1e3  # ms


def run_kernel_bench(device: torch.device, batch: int, ctx: int, d_model: int, dtype: torch.dtype) -> None:
    m = d_model // 16
    shape = (batch, ctx, m, 16)
    print(f"\n=== Raw Cl(3,1) Kernel Fwd+Bwd Benchmark (shape={shape}, dtype={dtype}, device={device}) ===")
    a = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    g = torch.zeros(m, device=device, dtype=torch.float32, requires_grad=True)

    real_m4 = RealM4Kernel(3, 1).to(device)
    cases: list[tuple[str, object, tuple[torch.Tensor, ...]]] = [
        ("RealM4Kernel (eager)", lambda x, y: real_m4.product(x, y) * 0.25, (a, b)),
        ("NativeM4 bmm (eager)", lambda x, y: m4_mul(x, y, "bmm"), (a, b)),
        ("NativeM4 unrolled (eager)", lambda x, y: m4_mul(x, y, "unrolled"), (a, b)),
        ("m4_geo_gate unrolled (eager)", lambda x, y, gl: m4_geo_gate(x, y, gl, backend="unrolled"), (a, b, g)),
    ]
    if HAS_TRITON and device.type == "cuda":
        cases.append(("NativeM4 triton (eager)", lambda x, y: m4_mul(x, y, "triton"), (a, b)))

    if device.type == "cuda":
        cases.extend(
            [
                ("RealM4Kernel (compile)", torch.compile(lambda x, y: real_m4.product(x, y) * 0.25), (a, b)),
                ("NativeM4 bmm (compile)", torch.compile(lambda x, y: m4_mul(x, y, "bmm")), (a, b)),
                ("NativeM4 unrolled (compile)", torch.compile(lambda x, y: m4_mul(x, y, "unrolled")), (a, b)),
                (
                    "m4_geo_gate unrolled (compile)",
                    torch.compile(lambda x, y, gl: m4_geo_gate(x, y, gl, backend="unrolled")),
                    (a, b, g),
                ),
            ]
        )

    baseline_ms = None
    for name, fn, inps in cases:
        ms = bench_fwd_bwd(fn, inps, device)
        if baseline_ms is None:
            baseline_ms = ms
        speedup = baseline_ms / max(ms, 1e-9)
        print(f"  {name:34s}: {ms:7.3f} ms  ({speedup:5.2f}x vs RealM4 eager)")


def run_gpt_bench(
    device: torch.device,
    preset: str,
    arms: list[str],
    batch: int,
    ctx: int | None,
    m4_backend: str,
    use_compile: bool,
    reps: int,
) -> None:
    autocast_dtype = None
    if device.type == "cuda":
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
    elif device.type == "mps":
        autocast_dtype = torch.bfloat16

    print(
        f"\n=== End-to-End CliffordGPT ({preset}) Step Benchmark "
        f"(B={batch}, backend={m4_backend}, compile={use_compile and device.type == 'cuda'}, dtype={autocast_dtype}) ==="
    )
    print(f"  {'Arm':18s} {'Params':>11s} {'ms/step':>9s} {'Tok/s':>11s} {'vs std':>8s}")

    std_tok_s = None
    for arm in arms:
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        kw = {"m4_backend": m4_backend}
        if ctx is not None:
            kw["context_len"] = ctx
        cfg = GPTConfig.from_preset(preset, arm, **kw)
        raw_model = CliffordGPT(cfg).to(device)
        total_params, _ = raw_model.count_params()
        opt = raw_model.configure_optimizers(lr=1e-3, device_type=device.type)
        model = torch.compile(raw_model) if (use_compile and device.type == "cuda") else raw_model

        x = torch.randint(0, cfg.vocab_size, (batch, cfg.context_len), device=device)
        y = torch.randint(0, cfg.vocab_size, (batch, cfg.context_len), device=device)

        def step():
            opt.zero_grad(set_to_none=True)
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            loss.backward()
            opt.step()

        for _ in range(3):
            step()
        sync(device)
        t0 = time.perf_counter()
        for _ in range(reps):
            step()
        sync(device)
        dt = (time.perf_counter() - t0) / reps
        tok_s = (batch * cfg.context_len) / max(dt, 1e-9)
        if std_tok_s is None:
            std_tok_s = tok_s
        rel = tok_s / std_tok_s * 100.0
        print(f"  {arm:18s} {total_params:11,d} {dt * 1e3:9.2f} {tok_s:11,.0f} {rel:7.1f}%")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=pick_device())
    p.add_argument("--preset", default="50m")
    p.add_argument("--arms", default="std-swiglu,diag-swiglu,sta-swiglu,sta-full,sta-tok-swiglu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--m4-backend", default="unrolled", choices=("unrolled", "bmm", "triton"))
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reps", type=int, default=10)
    args = p.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    cfg0 = GPTConfig.from_preset(args.preset, "std-swiglu")
    ctx = args.ctx or cfg0.context_len

    run_kernel_bench(device, args.batch, ctx, cfg0.d_model, dtype)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    run_gpt_bench(device, args.preset, arms, args.batch, ctx, args.m4_backend, args.compile, args.reps)


if __name__ == "__main__":
    main()
