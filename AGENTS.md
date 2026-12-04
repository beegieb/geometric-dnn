# geometric-dnn — Project Rules & Memory

Tests whether treating an $N$-dimensional hidden vector as a multivector in $\mathrm{Cl}(n, 0)$ ($N = 2^n$) and using geometric products improves sample efficiency and generalization at the same parameter budget.

## Project Memory

This project keeps its own isolated memory in `.agents/memory/` so history stays clean and separate from other projects:

- `.agents/memory/active.md` — Current focus, status, open questions, and next steps.
- `.agents/memory/decisions.md` — Durable design decisions, experimental invariants, and findings.
- `.agents/memory/log.md` — Concise, dated (`YYYY-MM-DD`) session and milestone log.

### Memory Workflow
- **Start of work / resuming:** Read `.agents/memory/active.md` when resuming project work or needing recent context; search `.agents/memory/decisions.md` and `.agents/memory/log.md` when past rationale or history is relevant.
- **Updating memory:** Update the appropriate file(s) in `.agents/memory/` after major milestones, completed experiments, key decisions, or whenever the user asks to remember something.
- **Keep it clean:** Keep entries concise, dated, factual, and strictly scoped to `geometric-dnn`. Do not duplicate large tables or raw logs that already live in `results/`.

## Repo Layout & Commands

- `src/gdnn/`: Core Clifford algebra (`blades.py`, `pauli.py`, `kernels.py`, `algebra.py`, `layers.py`) and experiments (`experiments/modadd.py`, `modadd_report.py`, `fraction.py`, `batched.py`, `runner.py`).
- `tests/`: Pytest suite (`uv run pytest`).
- `bench/kernels.py`: Kernel benchmarks (`uv run python bench/kernels.py`).
- `scripts/colab.py`: Headless Google Colab GPU runner (`suite`, `probe`, `exp1`, `fraction`).

## Experimental Invariants

- Early stopping uses **validation accuracy only** ($\ge 99\%$ for 10 consecutive evaluations = 500 steps); never peek at the test set.
- Each seed varies initialization, train/val/test split, and any random block structure (`scrambled`, `xor-scrambled`, `random`) independently.
- Experiment 1b uses the symmetric 4x4 grid (`lr` $\in \{0.01, 0.03, 0.1, 0.3\}$, `wd` $\in \{0.1, 0.3, 1, 3\}$) across all 8 groups (`modadd`, `z11xz11`, `d60`, `z37k3`, `z29k4`, `z19k6`, `s5`, `f110`).
- Raw `.jsonl` logs, `.log` files, and model checkpoints (`results/**/models/`) are git-ignored; keep markdown reports (`report.md`, `summary.md`) lightweight and version-controlled.
