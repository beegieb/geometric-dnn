# geometric-dnn — Interactive Web Presentation

Interactive research presentation covering the Clifford algebra hypothesis, `Cl(n, 0)` Pauli / Walsh-Hadamard matrix isomorphism, controlled model architecture arms, Experiment 1 grokking & mechanistic diagnostics, and Experiment 1b's 8-group sample-efficiency frontier.

## Viewing

Open `presentation/index.html` directly in any modern browser (works cleanly over `file://` with zero server or internet required), or serve locally:

```sh
python3 -m http.server 8000 --directory presentation
```

Press **`P`** to toggle **Presentation Deck Mode** and use **`←` / `→`** to step between sections.

## Updating With New Experiment Results

Whenever new Colab or local experiment runs finish in `results/`, regenerate the data bundle with one command:

```sh
python3 scripts/build_presentation.py
```

The build script automatically scans `results/` and ingests:
- Any new Experiment 1 directories (`results/<name>/final.jsonl` and `report.md`),
- Any new Experiment 1b groups (`results/fraction/<group>/final.jsonl` and `report.md`),
- Any new model arms (e.g., `graded-1-grade`, `xor-scrambled`, `twosided-*`, `lowrank-*`, `dense`),
- New training fractions, updated curves, and mechanistic diagnostics.

Then reload `presentation/index.html` (or drag-and-drop the updated `presentation/data.json` into the status modal in the top-right corner).
