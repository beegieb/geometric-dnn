# geometric-dnn

Tests whether treating an $N$-dimensional hidden vector as a multivector in a $\log_2(N)$-generator
geometric algebra $\mathrm{Cl}(n, 0)$, and replacing dense inner products or elementwise nonlinearities
with geometric products, improves sample efficiency and generalization at the same parameter budget.

## Layout

- `src/gdnn/blades.py`: blade bitmask convention and reordering signs
- `src/gdnn/pauli.py`: matrix representation of $\mathrm{Cl}(n, 0)$ as Pauli strings
- `src/gdnn/kernels.py`: three geometric-product kernels (`CayleyKernel`, `RegularKernel`, `MatrixKernel`)
- `src/gdnn/algebra.py`: `Algebra(n)` public entry point and `pick_device()`
- `src/gdnn/layers.py`: the two-sided layer $x \mapsto \sum_k a_k x b_k$
- `src/gdnn/experiments/modadd.py`: Experiment 1, two-token finite-group tasks with interchangeable hidden blocks
- `src/gdnn/experiments/modadd_report.py`: Experiment 1 performance, representation, and CKA reports
- `src/gdnn/experiments/fraction.py`: Experiment 1b, shrinking training-fraction sweep across 8 finite groups
- `src/gdnn/experiments/runner.py`: backend-agnostic, multi-worker GPU runner (`probe`, `exp1`, `fraction`)
- `bench/kernels.py`: kernel timing against a dense layer of the same width
- `scripts/colab.py`: Google Colab GPU runner using `google-colab-cli`

## Quick Start (Local)

```sh
uv sync
uv run pytest
uv run python bench/kernels.py
```

### Library Example

```python
import torch
from gdnn import Algebra, pick_device

device = pick_device()
alg = Algebra(10).to(device)            # Cl(10, 0): 1,024 coefficients per multivector
a, b = torch.randn(2, 256, alg.dim, device=device)
ab = alg.gp(a, b)                       # geometric product, shape (256, 1024)

m = alg.matrix.to_matrix(a)             # (256, 1, 32, 32): the same multivectors as matrices
ab_again = alg.matrix.from_matrix(alg.matrix.matmul(m, alg.matrix.to_matrix(b)))
```

## Running on Google Colab (Compute Units via CLI)

One-time setup to install Google's official headless Colab CLI:

```sh
uv tool install google-colab-cli
```

The first `colab new` opens Google OAuth in your browser to link your Google account and Colab Compute Units.
`scripts/colab.py` uploads a tiny code bundle (~30 KB), uses Colab's pre-installed CUDA PyTorch, runs
multiple independent training configs concurrently on a single GPU (`--workers 8`), syncs results back to
`results/`, and automatically stops the Colab VM when done:

```sh
# 1. Run tests and CUDA kernel benchmarks on a Colab T4
uv run python scripts/colab.py suite --gpu T4

# 2. Measure single-run speed and batched ensemble scaling on a Colab GPU
uv run python scripts/colab.py probe --gpu T4 --arms relu,square,gsquare,scrambled --batch-list 1,8,16

# 3. Run Experiment 1 (all 3 stages + report.md) with automatic GPU batching + torch.compile
uv run python scripts/colab.py exp1 --gpu T4 --name modadd --arms relu,square,gsquare,scrambled

# 4. Run Experiment 1b fraction sweep across groups (resumes locally; supports --shards K parallel VMs)
uv run python scripts/colab.py fraction --gpu T4 --arms square,relu,gsquare,scrambled --tasks z11xz11,d60,f110,z37k3,z29k4,z19k6 --shards 3
```

To keep a warm GPU session across iterations, pass `--session dev --keep` on the first run and
`--session dev --reuse-session --keep` on follow-ups, then stop it when finished with `colab stop -s dev`.
Pass `--dry-run` to inspect commands and bundle sizes without starting a VM.

## Experiment 1 & Experiment 1b (Local Multi-Worker CLI)

Both experiments can also be run directly via `gdnn.experiments.runner` (locally on MPS/CUDA/CPU, or inside any remote GPU shell):

```sh
# Experiment 1 (3-stage selection: grid on seed 0 -> top 3 on seeds 1-3 -> winner on seeds 4-10)
uv run python -m gdnn.experiments.runner exp1 --name modadd --arms relu,square,gsquare,scrambled

# Experiment 1b (shrinking training fraction across groups with symmetric lr/wd grids)
uv run python -m gdnn.experiments.runner fraction --arms square,relu,gsquare,scrambled --tasks modadd,s5
```

Design notes:
- Early stopping uses **validation accuracy only** (holding $\ge 99\%$ for 10 consecutive evaluations = 500 steps), never peeking at the test set.
- Each seed varies model initialization, the train/val/test split, and any random block structure (`scrambled`, `xor-scrambled`, `random` basis/partition) independently.
- Experiment 1b evaluates all arms on the same symmetric 4x4 grid (`lr` $\in \{0.01, 0.03, 0.1, 0.3\}$, `wd` $\in \{0.1, 0.3, 1, 3\}$) across all 8 groups (`modadd`, `z11xz11`, `d60`, `z37k3`, `z29k4`, `z19k6`, `s5`, `f110`).
- Raw `.jsonl` logs and `.pt` checkpoints are git-ignored; markdown reports (`report.md`, `summary.md`) stay lightweight and version-controllable.
