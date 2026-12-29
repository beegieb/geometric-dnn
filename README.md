# geometric-dnn

**Spacetime Clifford Algebra ($\mathrm{Cl}(p, q)$) Representations and Gated-Residual Geometric Attention — From Finite-Group Grokking to 124M GPT-2 Small**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Read the full paper:** [Web Paper & Interactive Explorer](https://beegieb.github.io/geometric-dnn/) · [PAPER.md](PAPER.md) (GitHub-native Markdown) · Local static site in [`docs/`](docs/)

`geometric-dnn` is an empirical and mechanistic investigation into a concrete architectural question: **what happens when a neural network treats hidden sub-vectors as multivectors in a Clifford algebra $\mathrm{Cl}(p, q)$—and composes them via associative geometric products rather than diagonal activations alone—under strict iso-parameter budgets?**

Across **9,369 controlled training runs** spanning eight finite groups, 3D rigid-motion ($O_h$) and permutation ($S_5$) sequence transformers, compositional language (SCAN), 3.1M TinyStories LMs, 50M FineWeb-Edu and Code+Math+Prose GPTs, and **124M GPT-2 Small models trained on 2.5B tokens**, this repository documents both where geometric algebra genuinely wins and where simpler 1D gated controls remain strong.

---

## Key Findings at a Glance

| Phase | Setting | Headline Result (Iso-Parameter) | Mechanistic Takeaway |
| :--- | :--- | :--- | :--- |
| **Exp 1 / 1b** | 8 finite groups (8,319 runs, $\mathrm{Cl}(8,0) \cong M_{16}(\mathbb{R})$) | **Phase transition at max irrep dim $\ge 3$:** `gsquare` hits `0.175`–`0.25` training fraction across all 5 higher-irrep non-abelian groups where `relu` fails (`>0.5`) and `scrambled` needs `0.30`–`0.40`. | Associative matrix structure lets single-layer quadratic blocks compose multi-dimensional non-abelian irreps directly. |
| **Phase 1 & 2** | 3D $O_h$, $S_5$, SCAN, TinyStories (3.1M) | `dense-geoglu` beats `SwiGLU` on $O_h$ (`0.930` vs `0.868`) and TinyStories (`6.39` vs `6.40` PPL, zero elementwise activations); `dense-sandwich` ($\hat{u}v\tilde{\hat{u}}$) reaches `0.928` on $O_h$. | Reversion breaks central pseudoscalar symmetry, collapsing `v`'s central `G0+G3` from `25%` $\to$ `6–8%` (and `14–16%` on English text). |
| **Phase 3** | Indefinite spacetime signatures $\mathrm{Cl}(p,q)$ | On `s5_seq`, all three indefinite 4D signatures crush Euclidean $\mathrm{Cl}(4,0)$ (`0.837`) and `scrambled[D=16]` (`0.711`): **`Cl(3,1)` hits `0.967±0.037`**. | Indefinite signatures split bivectors into compact rotations ($B^2=-1$) and hyperbolic boosts ($B^2=+1$); $\mathrm{Cl}(3,1)\cong M_4(\mathbb{R})$ holds $S_5$'s 4D irrep natively. |
| **Phase 4** | Balanced Sigmoid-Gated Clifford Attention | Variance-preserving convex blend between Copy $C_t$ and Compose $\hat{Q}_t \star C_t$ hits **`0.999` / `0.999`** on `s5_seq` / `oh_pose` and sets the all-time TinyStories record (**`6.33±0.01` PPL** vs `std` `6.41±0.03`). | Ungated $\hat{Q}_t \star C_t$ suffers a *copy-head conflict* on natural language; balanced $g_h=\sigma(\gamma_h)$ (init `0.5`) resolves it and induces spontaneous Copy vs. Compose head specialization. |
| **Phase 5** | Native $M_4(\mathbb{R})$ Kernel & 50M GPT (500M tok) | Orthonormal $M_4(\mathbb{R})$ kernel is **4.8× faster** (93–96% of `std` throughput). Both `diag-tok` (`2.4890`) and `sta-tok` (`2.4996`) beat `std` (`2.5104`) on Code+Math+Prose. | Discovered **10.6× Grade-0 identity surge** in early layers, **5/5 induction-head separation** ($r=-0.89$), and the **Shared-$Q$ Interference Law** (verified via Disjoint Head-Split `2.4953`). |
| **Phase 6** | **124M GPT-2 Small × 2.5B tokens** (Code+Math+Prose) | Both gated arms break sub-8.0 PPL: **`diag-tok` `2.0725` (`7.94` PPL)**, **`sta-tok` `2.0764` (`7.98` PPL)** vs `std` `2.0863` (`8.05` PPL). `50M → 124M` shrinks the `sta`/`diag` gap **2.7× overall** and **6.4× on Code**. | Causal stage-surgery proves a **3-Stage 12-Layer Spacetime Circuit**: `L0–L4` near-identity Lie perturbations (`81.6%` `G0`, 13.1× random) $\to$ `L5–L7` Copy bottleneck (8 heads = 5.6% control induction) $\to$ `L8–L11` full Clifford composition (`g=0.655`). |

---

## Writeup & Interactive Companions

- **Full Research Paper (Markdown):** [PAPER.md](PAPER.md) — complete mathematical formulation, experimental protocol, tables, mechanistic analyses, causal ablations, and honest limitations.
- **GitHub Pages Site (`docs/`):**
  - `docs/index.html` — publication-style HTML edition of the paper with KaTeX math, inline vector figures, and BibTeX.
  - `docs/explorer/index.html` — **Spacetime 50M & 124M Interactive Explorer** (zero backend required): inspect attention X-rays, the 64-head Copy/Compose brain map, the 10.6×/13.1× Grade-0 identity discovery, 3D semantic geometry, the 8-arm 50M Code+Math lab, and the 124M 3-stage causal surgery lab.
- **Additional Local Tools:**
  - `scripts/serve_50m_explorer.py` — optional live inference server for typing custom prompts into locally trained 50M checkpoints.
  - `inspector/` + `scripts/serve_124m_inspector.py` — optional live 3-way 124M trace, logit-lens, and causal gate-surgery studio (requires local Phase 6 checkpoints).
  - `presentation/` — full slide-deck dashboard and intuitive visual developer guide.

To preview the GitHub Pages site locally:

```sh
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000/ (paper) or http://localhost:8000/explorer/ (interactive explorer)
```

---

## Quick Start

```sh
# Install core library + test dependencies
uv sync

# Run the unit test suite
uv run pytest

# Optional: install LLM tokenization / dataset extras for Phase 5–6 scripts
uv sync --extra llm
```

### Core Library Example

```python
import torch
from gdnn import Algebra, pick_device
from gdnn.m4_fused import m4_mul, blades_to_m4, m4_to_blades

device = pick_device()

# 1. General Clifford algebra Cl(p, q) — e.g. Cl(3, 1) Minkowski Spacetime Algebra
sta = Algebra(3, 1).to(device)            # 16D multivectors, exact M_4(R) kernel
a, b = torch.randn(2, 256, sta.dim, device=device)
ab = sta.gp(a, b)                         # geometric product in blade basis

# 2. Zero-overhead orthonormal M_4(R) representation (used in 50M / 124M CliffordGPT)
a_m4, b_m4 = blades_to_m4(a, 3, 1), blades_to_m4(b, 3, 1)
ab_m4 = m4_mul(a_m4, b_m4)                # 4.8x faster fused 4x4 real matmul
assert torch.allclose(m4_to_blades(ab_m4, 3, 1), ab / 4.0, atol=1e-5)
```

### Building a 50M or 124M Spacetime GPT

```python
from gdnn.gpt import CliffordGPT, GPTConfig

cfg = GPTConfig.from_preset("124m", "sta-tok-swiglu")  # 124.03M params, Cl(3,1) token-gated attn
model = CliffordGPT(cfg)
```

---

## Reproducing Experiments

All experiments use validation-only selection and early stopping (never peeking at test metrics), with independent random seeds varying initialization, splits, and random control structures.

```sh
# Kernel microbenchmarks (general Cl(p, q) and native M_4(R) vs dense)
uv run python bench/kernels.py
uv run python bench/m4_bench.py

# Experiment 1 & 1b: Finite-group grokking & 8-group sample-efficiency frontier
uv run python -m gdnn.experiments.runner exp1 --name s5 --arms relu,square,gsquare,scrambled
uv run python -m gdnn.experiments.runner fraction --arms square,relu,gsquare,scrambled --tasks modadd,s5

# Phase 1, 3, 4: O_h rigid motions & S_5 sequence transformers (Euclidean, Spacetime, Clifford Attn)
uv run python -m gdnn.experiments.phase1_sweep --task oh_pose
uv run python -m gdnn.experiments.spacetime_seq
uv run python -m gdnn.experiments.phase4_attn --gated-balanced

# Phase 2A / 2B: SCAN compositional language & TinyStories Nano-LM
uv run python -m gdnn.experiments.scan_clifford --split simple
uv run python -m gdnn.experiments.tinystories_clifford --arm dense-geoglu

# Phase 5 & 6: 50M / 124M CliffordGPT pretraining & deep causal probing
uv run python -m gdnn.experiments.fineweb_gpt --preset 50m --arm sta-tok-swiglu --max-tokens 500000000
uv run python -m gdnn.experiments.deep_probe_124m --models-dir results/phase6_codemath_124m
```

For headless Google Colab GPU orchestration (multi-shard sweeps and chunked 124M resume), see [`scripts/colab.py`](scripts/colab.py) and [`scripts/run_124m_arm.py`](scripts/run_124m_arm.py).

---

## Repository Layout

```text
├── PAPER.md                       # Complete paper-style writeup (GitHub Markdown)
├── docs/                          # GitHub Pages static site (HTML paper + interactive Explorer)
│   ├── index.html                 # Distill/arXiv-style paper with KaTeX & vector figures
│   └── explorer/                  # Interactive 50M & 124M Spacetime Explorer
├── src/gdnn/
│   ├── blades.py, pauli.py        # Arbitrary-signature Cl(p, q) blade algebra & matrix reps
│   ├── kernels.py, algebra.py     # Cayley, Regular, Matrix, and RealM4 kernels; Algebra(p, q)
│   ├── m4_fused.py                # Orthonormal M_4(R) fused unrolled / Triton kernels
│   ├── layers.py                  # GeoGLU, CliffordSandwich, CliffordAttention, Rotor-RoPE, controls
│   ├── gpt.py                     # Modern CliffordGPT (50M / 124M, RoPE, QK-Norm, FlashAttention)
│   ├── probes.py                  # Grade energy, commutator, versor, and Minkowski light-cone probes
│   └── experiments/               # Reproducible trainers & probes across Phases 0–6
├── tests/                         # Pytest suite covering algebra, kernels, layers, GPT, and probes
├── bench/                         # Kernel and M_4(R) throughput benchmarks
├── results/                       # Version-controlled markdown reports & probe summaries (Phases 0–6)
├── explorer/, inspector/          # Local interactive explorers & live 124M surgery studio
├── presentation/                  # Research slide deck & intuitive developer visual guide
└── scripts/                       # Colab runner, site builders, and local inference servers
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you build on this code or experimental findings, please cite:

```bibtex
@misc{horbal2026geometricdnn,
  author       = {Horbal, Miroslaw},
  title        = {Spacetime Clifford Algebra in Neural Networks: From Finite-Group Grokking to 124M-Parameter Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/beegieb/geometric-dnn}}
}
```
