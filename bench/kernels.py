"""Time the geometric-product kernels against a dense layer of the same width.

Every figure is microseconds per product (or per row, for the dense layer), measured on a batch.
Kernels whose intermediates would exceed the memory budget run on a smaller batch.

    uv run python bench/kernels.py
    uv run python bench/kernels.py --device cpu --sizes 8 10 --batch 4096
"""

from __future__ import annotations

import argparse
import time

import torch

from gdnn import Algebra, pick_device
from gdnn.kernels import CayleyKernel, RegularKernel


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def time_call(fn, device: str, reps: int) -> float:
    """Seconds per call, best of three timed runs after a warm-up."""
    for _ in range(3):
        fn()
    sync(device)
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        sync(device)
        best = min(best, (time.perf_counter() - start) / reps)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8, 9, 10, 11, 12, 14])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--budget-gb", type=float, default=4.0, help="memory budget for intermediates")
    args = parser.parse_args()
    device = args.device
    budget = int(args.budget_gb * 2**30 / 4)  # float32 elements

    print(f"device={device} torch={torch.__version__} batch={args.batch} (microseconds per product)")
    columns = ["n", "dim", "matrix form", "cayley", "regular", "dense", "matrix total", "to_matrix x2", "matmul", "from_matrix"]
    print(" ".join(f"{c:>13}" for c in columns))

    for n in args.sizes:
        alg = Algebra(n).to(device)
        k = alg.matrix
        dim = alg.dim
        shape = f"{k.components}x{k.size}x{k.size} {'C' if k.is_complex else 'R'}"

        def per_product(product, elements_per_product: int) -> float:
            batch = max(1, min(args.batch, budget // elements_per_product))
            a = torch.randn(batch, dim, device=device)
            b = torch.randn(batch, dim, device=device)
            return time_call(lambda: product(a, b), device, args.reps) / batch * 1e6

        with torch.no_grad():
            cells = [f"{n:>13}", f"{dim:>13}", f"{shape:>13}"]

            if n <= CayleyKernel.MAX_N:
                cells.append(f"{per_product(alg.kernel('cayley').product, dim * dim):>13.3f}")
            else:
                cells.append(f"{'-':>13}")

            if n <= RegularKernel.MAX_N and dim * dim <= budget:
                cells.append(f"{per_product(alg.kernel('regular').product, dim * dim):>13.3f}")
            else:
                cells.append(f"{'-':>13}")

            if dim * dim <= budget:
                weight = torch.randn(dim, dim, device=device)
                cells.append(f"{per_product(lambda a, b: a @ weight, dim):>13.3f}")
                del weight
            else:
                cells.append(f"{'-':>13}")

            a = torch.randn(args.batch, dim, device=device)
            b = torch.randn(args.batch, dim, device=device)
            ma, mb = k.to_matrix(a), k.to_matrix(b)
            scale = 1e6 / args.batch
            cells.append(f"{time_call(lambda: k.product(a, b), device, args.reps) * scale:>13.3f}")
            cells.append(f"{2 * time_call(lambda: k.to_matrix(a), device, args.reps) * scale:>13.3f}")
            cells.append(f"{time_call(lambda: k.matmul(ma, mb), device, args.reps) * scale:>13.3f}")
            cells.append(f"{time_call(lambda: k.from_matrix(ma), device, args.reps) * scale:>13.3f}")
        print(" ".join(cells))


if __name__ == "__main__":
    main()
