# Spacetime Clifford Algebra in Neural Networks: From Finite-Group Grokking to 124M-Parameter Language Models

**Miroslaw Horbal** · 2026  
Repository: [github.com/beegieb/geometric-dnn](https://github.com/beegieb/geometric-dnn) · Web Edition & Interactive Explorer: [beegieb.github.io/geometric-dnn](https://beegieb.github.io/geometric-dnn/) ([`docs/`](docs/index.html))

---

## Abstract

Most neural networks operate on unstructured Euclidean vectors using dense linear layers, elementwise nonlinearities, and linear value aggregation in attention. Elementwise operations are fast and expressive, but they act coordinate-by-coordinate and carry no built-in algebraic bias toward non-commutative composition. In this study, we test whether interpreting hidden sub-vectors as multivectors in a real Clifford algebra $\mathrm{Cl}(p, q)$—whose geometric product is bilinear, associative, non-commutative, and parameter-free—improves sample efficiency, generalization, or internal interpretability once parameter budgets and generic bilinear mixing are carefully controlled.

Across 9,369 controlled training runs spanning eight finite groups, 3D rigid-motion ($O_h$) and symmetric-group ($S_5$) sequence transformers, compositional language (SCAN), 3.1M-parameter TinyStories language models, 50M-parameter FineWeb-Edu and Code+Math+Prose GPTs, and 124M-parameter GPT-2 Small models trained on 2.5B tokens, we observe four main patterns:

1. **Finite-group grokking ($d_{\max} \ge 3$):** In single-layer two-token group composition (8,319 runs, $\mathrm{Cl}(8,0) \cong M_{16}(\mathbb{R})$), diagonal coordinate squaring is most sample-efficient on abelian and dihedral groups ($d_{\max} \le 2$), but once the largest irreducible representation reaches $d_{\max} \ge 3$, ReLU fails across all five groups (failing at the largest tested fractions, 0.4–0.5) and coordinate squaring degrades sharply. An associative geometric square (`gsquare`) generalizes down to 0.175–0.25 training fraction across all five higher-irrep groups, outperforming a matched non-associative random-sign bilinear control (`scrambled`, 0.30–0.40) by 0.05–0.15 in data fraction and converging 2.7× faster on $S_5$.
2. **Indefinite signatures and native $M_4(\mathbb{R})$ execution:** On $S_5$ sequence tracking (`s5_seq`), indefinite 4D signatures outperform both Euclidean $\mathrm{Cl}(4,0)$ (0.837) and a 16D scrambled control (0.711), with Minkowski $\mathrm{Cl}(3,1)$ reaching 0.967 ± 0.037. On 3D pose tracking (`oh_pose`), however, the 16D scrambled FFN control (0.918 ± 0.102) matches or exceeds every Clifford FFN signature. Exploiting the exact Euclidean isometry $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$ removes per-layer basis transforms (4.80× eager Triton speedup, 4.31× compiled), bringing 50M-parameter spacetime GPT training to 93%–96% of standard GPT throughput on an NVIDIA L4 (88.3% at 124M on L4) while allowing lossless recovery of $\mathrm{Cl}(3,1)$ blades for analysis.
3. **Balanced-gated Clifford attention:** Applying the query multivector to the aggregated attention context ($\hat{Q}_t \star C_t$) preserves $O(T)$ FlashAttention compatibility and reaches 1.000 ± 0.001 on `s5_seq` and 1.000 ± 0.000 on `oh_pose`, but lags standard attention by +0.04 perplexity on 3.1M TinyStories because verbatim copying heads lack an additive passthrough. Interpolating linearly between $C_t$ and $\hat{Q}_t \star C_t$ via a sigmoid gate initialized at 0.5 resolves this conflict, preserving 0.999 accuracy on both group sequence tasks while improving over standard attention on TinyStories (6.33 ± 0.01 vs. 6.41 ± 0.03 PPL across 2 seeds) and on 50M–124M language models.
4. **Language-model scaling and mechanistic structure:** At 50M and 124M parameters, both token-gated attention variants outperform standard GPT (`std-swiglu`, 2.0863 loss / 8.05 PPL at 124M × 2.5B tokens). Commutative 1D token-gated attention (`diag-tok-swiglu`, 2.0725 / 7.94 PPL) retains the lowest overall validation loss at both scales, while iso-parameter $\mathrm{Cl}(3,1)$ attention (`sta-tok-swiglu`, 2.0764 / 7.98 PPL) narrows the single-seed gap from 0.0106 to 0.0039 nats overall (2.7× absolute, 2.2× relative) and from 0.0115 to 0.0018 nats on Python code (6.4× absolute, 5.1× relative), leading on exact induction copying (96.4% vs. 94.9%). Gate interventions on 98,304 locked validation tokens show that both `sta-tok-swiglu` and `diag-tok-swiglu` self-organize into a shared three-stage depth pipeline (early conditioning, a mid-network copying corridor where 8 of 144 heads carry nearly all synthetic induction copying, and late composition), while $\mathrm{Cl}(3,1)$ additionally exposes a strong layer-wise scalar-identity concentration (up to 81.6% in Layer 0 vs. 6.25% isotropic) and reveals why naive shared-query hybrids underperform due to conflicting query-basis demands.

---

## 1. Introduction

Modern Transformers combine dense matrix projections with elementwise nonlinearities (`ReLU`, `GELU`, `SwiGLU`) and linear weighted sums of attention values. That design maps cleanly onto GPU matrix units and is universally expressive at sufficient width, but every nonlinear step is strictly diagonal and commutative. Representing compositions of non-commuting transformations—rotations, permutations, or stateful symbolic updates—must therefore be synthesized indirectly across layers rather than computed natively inside a single interaction.

Clifford (geometric) algebras $\mathrm{Cl}(p, q)$ offer a simple alternative primitive. Partitioning a hidden vector of width $d_{\text{model}} = M \cdot 2^{p+q}$ into $M$ multivectors equips each block with a bilinear, associative, non-commutative, grade-structured product at zero extra parameters. Yet evaluating whether Clifford structure genuinely helps—rather than acting as an expensive source of extra capacity or generic quadratic cross-terms—requires controls that are often missing from architectural comparisons:

- **Matched parameter budgets:** Single-layer finite-group arms use zero block parameters; multi-head FFN and attention sweeps match total parameters to within a few percent, and key language-model pairs (`diag-swiglu` vs. `sta-swiglu`; `diag-tok-swiglu` vs. `sta-tok-swiglu` vs. `headsplit-tok-swiglu`) are exact iso-parameter down to the single parameter. Where token-conditioned gating adds a small projection (`+0.25%` at 50M, `+0.36%` at 124M vs. `std-swiglu`), we report exact counts explicitly.
- **Non-associative bilinear controls (`scrambled`):** Every Clifford product is paired against a fixed random-sign ($\pm 1$) bilinear control of identical head width and expected output variance, isolating associativity and grade structure from generic cross-coordinate mixing.
- **Commutative 1D multiplicative controls (`square`, `diag-gate`, `diag-res-gate`, `diag-tok-gate`):** Every multiplicative geometric layer is compared against an elementwise Hadamard counterpart to test whether cross-coordinate non-commutativity outperforms simpler 1D gating.
- **Validation-only model selection:** Hyperparameter tuning and early stopping never touch test splits, and every random seed independently varies weight initialization, data splits, and any random control sign tables.

We organize the investigation around four empirical questions:
1. When does associativity in a Clifford product beat both diagonal nonlinearities and non-associative bilinear mixing? (§3)
2. How should Clifford products and metric signatures $\mathrm{Cl}(p, q)$ be embedded inside multi-layer Transformers? (§4–§5)
3. How do native $M_4(\mathbb{R})$ Clifford Transformers compare to standard GPT and 1D gated baselines at 50M and 124M parameters? (§6)
4. What internal circuits emerge inside gated spacetime Transformers, and which properties are unique to $\mathrm{Cl}(3,1)$ versus shared with 1D gated attention? (§7)

---

## 2. Mathematical Foundations & Native $M_4(\mathbb{R})$ Kernels

### 2.1 Clifford Algebras $\mathrm{Cl}(p, q)$ and Sign Convention

Throughout this paper and codebase (`src/gdnn/`), we follow the **Geometric Algebra / Physics convention** ($v^2 = +Q(v)$; Lounesto, 2001; Dorst et al., 2007; Ruhe et al., 2023), rather than the opposing differential-geometry convention ($v^2 = -Q(v)$; Lawson & Michelsohn, 1989) which swaps $(p, q)$. Specifically, the real Clifford algebra $\mathrm{Cl}(p, q)$ of dimension $D = 2^n$ ($n = p + q$) is generated by $n$ mutually anticommuting basis vectors $e_1, \dots, e_n$ satisfying:
$$e_i e_j + e_j e_i = 0 \quad (i \neq j), \qquad e_i^2 = \begin{cases} +1 & 1 \le i \le p, \\ -1 & p < i \le p + q. \end{cases}$$

Ordered products of generators form $2^n$ basis blades $e_A$ indexed by $n$-bit masks $A \in \{0, \dots, 2^n - 1\}$, where bit $i - 1$ indicates the presence of $e_i$ and the **grade** $k = |A| \in \{0, \dots, n\}$ counts set bits. Any multivector $x = \sum_A x_A e_A$ decomposes orthogonally into scalars ($G_0$), vectors ($G_1$), bivectors ($G_2$), trivectors ($G_3$), and so on up to the pseudoscalar ($G_n$).

For any pair of distinct basis vectors $i < j$, define the basis bivector $e_{ij} := e_i e_j$. Because $e_i$ and $e_j$ anticommute, squaring $e_{ij}$ introduces a minus sign:
$$e_{ij}^2 = e_i e_j e_i e_j = -e_i^2 e_j^2.$$
Consequently, in Euclidean $\mathrm{Cl}(n, 0)$ (where every basis vector squares to $+1$), every basis bivector satisfies $e_{ij}^2 = -1$ and generates compact rotations via $\exp(\theta e_{ij}) = \cos\theta + e_{ij}\sin\theta$. In an indefinite signature ($p > 0, q > 0$), spatial planes ($i, j \le p$) still satisfy $e_{ij}^2 = -1$, whereas mixed planes combining a $+1$ generator and a $-1$ generator satisfy $e_{ij}^2 = -(+1)(-1) = +1$ and generate non-compact hyperbolic boosts $\exp(\phi e_{ij}) = \cosh\phi + e_{ij}\sinh\phi$.

The **reversion** anti-automorphism $\tilde{x}$ reverses generator order within each blade, multiplying grade-$k$ components by $(-1)^{k(k-1)/2}$. In $\mathrm{Cl}(3, 0)$, unit even-grade rotors $R \in G_0 \oplus G_2$ act on vectors via the grade-preserving **sandwich product** $v \mapsto R v \tilde{R}$.

To inspect learned multivectors against isotropic Gaussian random baselines, we track three algebra-native diagnostics (`src/gdnn/probes.py`):
- **Grade energy spectrum:** $E_k(x) = \|\langle x \rangle_k\|_2^2 / \|x\|_2^2$. For isotropic Gaussian multivectors in $n = 4$, expected grade shares are binomial: $E_0 = 1/16 = 0.0625$, $E_1 = E_3 = 4/16 = 0.250$, $E_2 = 6/16 = 0.375$, $E_4 = 1/16 = 0.0625$ (and for $n = 3$: $0.125, 0.375, 0.375, 0.125$).
- **Live commutator ratio:** Writing $[u, v] = uv - vu$ and $\{u, v\} = uv + vu$,
  $$\rho(u, v) = \frac{\|[u, v]\|_2}{\|[u, v]\|_2 + \|\{u, v\}\|_2} \in [0, 1].$$
  For isotropic Gaussian pairs, empirical baselines are $\rho_{\text{rand}} = 0.431$ in $\mathrm{Cl}(3, 0)$ and $\rho_{\text{rand}} = 0.485$ in $\mathrm{Cl}(3, 1)$.
- **Versor residual:** $\|x\tilde{x} - \langle x\tilde{x}\rangle_0\|_2 / \|x\tilde{x}\|_2 \in [0, 1]$, which vanishes whenever $x\tilde{x}$ is purely scalar (satisfied by rotors, reflections, and products of invertible vectors).

We also logged a coordinate-plane bivector ratio in $\mathrm{Cl}(3,1)$ comparing Euclidean energy on the three boost planes ($e_{14}, e_{24}, e_{34}$) against the three spatial rotation planes ($e_{12}, e_{13}, e_{23}$). Note that in 4D a general bivector is not simple ($B^2$ is generally not a scalar), so this ratio is frame-dependent rather than Lorentz-invariant; in our 124M language model it remained near the 0.50 random baseline across every layer (§7.1).

### 2.2 Matrix Representations & Native Orthonormal $M_4(\mathbb{R})$ Execution

Direct Cayley-table multiplication costs $O(D^2)$ operations per product. Under our $(+,-)$ convention, the Artin–Wedderburn classification yields faithful real, complex, or quaternionic matrix representations that cut complexity to $O(D^{1.5})$:
- $\mathrm{Cl}(8, 0) \cong M_{16}(\mathbb{R})$ (256D $\leftrightarrow 16 \times 16$ real matrices; used in §3),
- $\mathrm{Cl}(3, 0) \cong M_2(\mathbb{C})$ (8D Pauli algebra; fused `_gp_cl3` kernel in §4–§5),
- $\mathrm{Cl}(3, 1) \cong \mathrm{Cl}(2, 2) \cong M_4(\mathbb{R})$ (16D Minkowski and neutral signatures $\leftrightarrow 4 \times 4$ real matrices),
- $\mathrm{Cl}(1, 3) \cong \mathrm{Cl}(4, 0) \cong M_2(\mathbb{H})$ (16D mostly-minus spacetime and 4D Euclidean algebras).

In our early sequence and 3.1M language-model experiments, `RealM4Kernel` projected 16D blade vectors into $4 \times 4$ matrices, multiplied them, and projected back on every layer. Although 2.5× faster than $\mathrm{Cl}(4,0)$ and 3.1× faster than a 16D scrambled kernel, those repeated basis transforms still left GPU throughput well below standard Transformers.

For 50M and 124M models (`src/gdnn/m4_fused.py`), we rescale the `RealM4Kernel` basis matrices by $1/2$ to form an **exact orthogonal isometry** $\Psi: \mathbb{R}^{16} \to \mathbb{R}^{4\times 4}$:
$$\langle \Psi(a), \Psi(b) \rangle_F = \langle a, b \rangle_{\mathbb{R}^{16}}, \qquad \Psi\!\left(\frac{a \star b}{\sqrt{16}}\right) = \tfrac{1}{2}\,\Psi(a)\,\Psi(b).$$

Rather than converting to and from blades at each layer, we store and train the hidden activations directly in flattened orthonormal $M_4(\mathbb{R})$ coordinates. Each scaled $\mathrm{Cl}(3,1)$ product reduces to an unrolled $4 \times 4$ real matrix multiplication (64 FMAs) that TorchInductor or Triton fuses into registers with neighboring normalization and gating—zero basis-projection overhead during training—while `m4_to_blades` maps any activation tensor losslessly back into standard bitmask $\mathrm{Cl}(3,1)$ blades for probing (`11/11` exact forward/backward equivalence tests in `tests/test_m4_fused.py`).

One subtlety deserves stating clearly: while the geometric product, dot products, Gaussian initialization, and decoupled L2 weight decay are invariant under the orthogonal change of basis $\Psi$, other Transformer components—specifically learned diagonal `RMSNorm` scales, pairwise `RoPE` rotations, and adaptive `AdamW` second moments—are coordinate-basis-dependent and therefore act in the $M_4(\mathbb{R})$ coordinate basis rather than the blade basis during training. Native $M_4(\mathbb{R})$ training is thus an exact algebraic reparameterization of $\mathrm{Cl}(3,1)$ multiplication, not a coordinate-free equivalence of the full optimizer trajectory.

| Kernel / End-to-End Configuration (NVIDIA L4, `bf16`) | Latency / Throughput | Relative Speed |
| :--- | ---: | ---: |
| `RealM4Kernel` (blade $\to M_4 \to$ blade, eager) | 4.05 ms | 1.00× |
| `NativeM4` (`torch.compile` unrolled register kernel) | 0.94 ms | **4.31×** |
| `NativeM4` (custom Triton kernel, eager) | 0.84 ms | **4.80×** |
| `CliffordGPT-50M` `std-swiglu` (`B=16, ctx=1024`, microbench) | 80.6K tok/s | 100.0% |
| `CliffordGPT-50M` `sta-swiglu` (`NativeM4`) | 75.0K tok/s | **93.0%** (95.8% steady) |
| `CliffordGPT-50M` `sta-tok-swiglu` (`NativeM4`) | 74.2K tok/s | **92.1%** (95.5% steady) |
| `CliffordGPT-50M` `sta-full` (`NativeM4` attn + FFN) | 68.4K tok/s | **84.8%** (90.0% steady) |
| `CliffordGPT-124M` `sta-tok-swiglu` vs. `std-swiglu` (L4 steady) | 32.8K vs. 37.1K tok/s | **88.3%** |

*Table 1: Native orthonormal $M_4(\mathbb{R})$ kernel microbenchmarks and end-to-end training throughput on NVIDIA L4 (`bench/m4_bench.py`, `results/phase5*`, `results/phase6_codemath_124m/`).*

---

## 3. Single-Layer Finite-Group Grokking: The $d_{\max} \ge 3$ Separation

We first isolate the representational effect of an associative non-commutative product in a single-layer binary group task: given two tokens $(a, b)$ from a finite group $G$ of order $|G| \in [110, 121]$, predict $a \cdot b$. Two separate embedding tables map $a$ and $b$ into $\mathbb{R}^{256}$, sum $h = e_a + e_b$, apply a **zero-parameter** hidden block, and classify $a \cdot b$ with a linear unembedding matrix (`src/gdnn/experiments/modadd.py`):

- `relu`: $\mathrm{ReLU}(h)$.
- `square`: elementwise $h \odot h$, naturally matched to 1D Fourier characters.
- `gsquare`: $h \star h / \sqrt{256}$ in $\mathrm{Cl}(8, 0) \cong M_{16}(\mathbb{R})$, expanding to $e_a^2 + e_b^2 + e_a e_b + e_b e_a$ through the blade-to-matrix orthogonal transform.
- `scrambled`: a non-associative control that reshapes $h$ into $16 \times 16$ and multiplies each of the $16^3$ structure constants of matrix multiplication by an independent fixed random sign $s_{ijk} \in \{-1, +1\}$ (scaled by $1/\sqrt{16}$ to match output variance in expectation, re-sampled per seed). Note that unlike `gsquare`, `scrambled` operates directly in matrix coordinates without an outer blade transform, a minor asymmetry under coordinate-dependent AdamW.

All four arms are swept over the same symmetric $4 \times 4$ grid ($\text{lr} \in \{0.01, 0.03, 0.1, 0.3\}$, $\text{wd} \in \{0.1, 0.3, 1, 3\}$) across eight finite groups ordered by maximum irreducible representation dimension $d_{\max}$: abelian $\mathbb{Z}_{113}$ (`modadd`, $d_{\max}=1$) and $\mathbb{Z}_{11} \times \mathbb{Z}_{11}$ (`z11xz11`, 1); dihedral $D_{60}$ (`d60`, 2); and five higher-irrep non-abelian groups—$\mathbb{Z}_{37} \rtimes \mathbb{Z}_3$ (`z37k3`, 3), $\mathbb{Z}_{29} \rtimes \mathbb{Z}_4$ (`z29k4`, 4), $\mathbb{Z}_{19} \rtimes \mathbb{Z}_6$ (`z19k6`, 6), $S_5$ (`s5`, 6), and $F_{110} = \mathbb{Z}_{11} \rtimes \mathbb{Z}_{10}$ (`f110`, 10). Early stopping uses validation accuracy only ($\ge 99\%$ held for 500 steps plus a 200-step buffer).

| Arm (0 block params) | `modadd` ($d_{\max}=1$) | `z11xz11` ($1$) | `d60` ($2$) | `z37k3` ($3$) | `z29k4` ($4$) | `z19k6` ($6$) | `s5` ($6$) | `f110` ($10$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `square` | **0.125 (0.125)** | **0.175 (0.2)** | **0.2 (0.2)** | > 0.5 | 0.3 (0.3) | 0.5 (–) | 0.35 (0.4) | > 0.5 |
| `relu` | 0.25 (0.25) | 0.25 (0.25) | 0.2 (0.25) | > 0.5 | > 0.5 | > 0.5 | > 0.4 | > 0.5 |
| `gsquare` | 0.2 (0.25) | 0.4 (0.4)* | 0.25 (–)* | **0.25 (0.3)** | **0.25 (0.3)** | **0.25 (0.25)** | **0.175 (0.25)** | **0.25 (0.3)** |
| `scrambled` | 0.2 (0.25) | 0.2 (0.25) | 0.25 (0.25) | 0.35 (0.4) | 0.3 (0.35) | 0.35 (0.5) | 0.3 (0.3) | 0.4 (0.4) |

*Table 2: Smallest training fraction down to which a majority of 7 fresh seeds hold $\ge 99\%$ test accuracy (all 7/7 seeds in parentheses; `>` indicates failure at the largest tested fraction, 0.4 on `s5` and 0.5 elsewhere; 8,319 total runs, `results/fraction/summary.md`). \*Strict monotone threshold note: `z11xz11` `gsquare` succeeded on 7/7 seeds at 0.3, 0.25, and 0.2 after a noisy hyperparameter pick at 0.35 (2/7); `d60` `gsquare` hit 7/7 at 0.4–0.3 and 6/7 at 0.25 after 5/7 at 0.5.*

The data separate cleanly at $d_{\max} = 3$. On abelian and dihedral groups ($d_{\max} \le 2$), 1D coordinate squaring (`square`) requires the fewest training examples (0.125–0.20), because 1D and 2D group characters can be assembled directly along independent coordinates. Once $d_{\max} \ge 3$, ReLU fails to generalize on all five groups at the largest tested fractions, and `square` either fails (`z37k3`, `f110`) or requires substantially more data (`z19k6` 0.5, `s5` 0.35). In contrast, `gsquare` holds a flat 0.175–0.25 threshold across every higher-irrep group, consistently outperforming non-associative `scrambled` (0.30–0.40) by 0.05–0.15 in training fraction.

Fixed-fraction mechanistic runs on $S_5$ (`results/s5/report.md`, 0.3 training fraction, 7 seeds) show why. `gsquare` reaches held 99% test accuracy in a median of 200 steps (7/7 seeds, 1.0000 accuracy), compared to 550 steps for `scrambled` (7/7), 900 steps for `square` (7/7), and never for `relu` (0/7, 0.9785 mean final accuracy). Group Fourier analysis reveals that `gsquare` concentrates 74% of its embedding energy into $S_5$'s faithful 4D standard (35%) and 5D (39%) irreps, lowers the effective rank of each $16 \times 16$ token matrix from 7.8 (untrained) to 5.5, and raises cross-token mixing energy from 0.50 to 0.75. Despite both being quadratic, `gsquare` and `scrambled` converge to nearly orthogonal hidden representations (linear CKA = 0.04).

---

## 4. Multi-Head Clifford FFNs & Indefinite Spacetime Signatures

### 4.1 Embedding Clifford Products in Multi-Layer Transformers

Scaling beyond a single global multivector requires partitioning width into $H$ heads of dimension $D = 2^{p+q}$ (`src/gdnn/layers.py`). We tested three Clifford FFN designs against `dense-gelu`, `dense-swiglu`, and `scrambled-geoglu` (using random $\pm 1$ XOR-diagonal signs) on two causal sequence composition tasks ($L = 4$ steps, 3 seeds, `results/phase1_sweep/`): `oh_pose` (tracking 48 3D octahedral poses under 90° rotations and axis reflections) and `s5_seq` (tracking 120 $S_5$ permutations). The three FFN variants are `clifford-bladegelu` (left-multiplication `CliffordLinear` projections with blade GELU), `dense-geoglu` (dense projections to $(u, v)$ followed by head-wise geometric product $u \star v / \sqrt{D}$ with no elementwise activation), and `dense-sandwich` (normalized reversion conjugation $\hat{u} \star v \star \tilde{\hat{u}}$).

| Arm ($\mathrm{Cl}(3,0)$, 151.7K–157.7K params) | `oh_pose` ($N=2000$) | `oh_pose` ($N=3000$) | `oh_pose` ($N=5000$) | `s5_seq` ($N=2500$) |
| :--- | :---: | :---: | :---: | :---: |
| `dense-gelu` | 0.539 ± 0.058 | 0.845 ± 0.067 | 0.908 ± 0.031 | 0.831 ± 0.031 |
| `dense-swiglu` | 0.734 ± 0.100 | 0.868 ± 0.045 | 0.978 ± 0.007 | 0.818 ± 0.088 |
| `clifford-bladegelu` | 0.439 ± 0.096 | 0.504 ± 0.096 | 0.819 ± 0.082 | — |
| `scrambled-bladegelu` | 0.478 ± 0.096 | 0.735 ± 0.033 | 0.894 ± 0.030 | — |
| `dense-geoglu` | 0.737 ± 0.039 | 0.930 ± 0.022 | 0.976 ± 0.025 | **0.858 ± 0.112** |
| `dense-geoglu-silu` | 0.716 ± 0.027 | 0.913 ± 0.049 | **0.979 ± 0.033** | 0.795 ± 0.065 |
| `dense-sandwich` | 0.609 ± 0.051 | 0.928 ± 0.051 | 0.968 ± 0.016 | 0.582 ± 0.077 |
| `scrambled-geoglu` | **0.788 ± 0.076** | **0.941 ± 0.079** | 0.964 ± 0.016 | 0.820 ± 0.065 |

*Table 3: Multi-head FFN comparison on `oh_pose` and `s5_seq` (test final-position accuracy, mean ± std over 3 seeds).*

Three practical findings guided all subsequent experiments. First, constraining linear projections to left Clifford multiplication (`clifford-bladegelu`) consistently underperformed both `dense-gelu` and `scrambled-bladegelu` across algebra sizes $n \in \{2, 3, 4\}$; keeping unconstrained dense projections and placing the Clifford product in the bilinear interaction (`GeoGLU`) works much better. Second, while bilinear FFNs beat `dense-swiglu` on `oh_pose` at $N=3000$ (0.930–0.941 vs. 0.868), `scrambled-geoglu` matched or exceeded `dense-geoglu` on `oh_pose` at $N=2000$ and $N=3000$, showing that FFN-level associativity alone does not consistently separate from generic quadratic mixing on 3D pose sequences.

Third, internal probes (`results/phase1_sweep/oh_pose/sandwich_and_probes.md`) showed that unconstrained `dense-geoglu` in $\mathrm{Cl}(3,0)$ stays close to isotropic grade energies `[0.125, 0.375, 0.375, 0.125]` because $\mathrm{Cl}(3,0)$ multiplication commutes with the central pseudoscalar phase $a + bI$, which freely mixes $G_0 \leftrightarrow G_3$ and $G_1 \leftrightarrow G_2$. Explicitly introducing reversion in `dense-sandwich` breaks that symmetry: on `oh_pose`, stream `v`'s central `G0+G3` energy fell from 25% to 12.5% in L0 and 11.5% in L1 (with token-averaged `v_by_token` dropping to 5.8%–8.0% and reflections concentrating 61.1% in Grade-1 vectors in L0), while Layer 1's live commutator ratio rose to 0.479 (vs. 0.431 random and 0.417 in `dense-geoglu`). The effect was localized rather than uniform across depth (`u` shifted to 55.2% even-grade only in L0 before returning to 49.3% in L1–L2), and `dense-sandwich` struggled on non-3D `s5_seq` (0.582), confirming it acts as a narrow 3D inductive bias.

We also tested these FFN architectures on two small language benchmarks: Lake & Baroni's SCAN (345K parameters, 3 layers, `results/phase2_scan/`) and TinyStoriesV2 (3.11M weight-tied parameters, 6 layers, $d=192$, 49.2M tokens seen, 2 seeds, `results/phase2_tinystories/report.md`). On SCAN `simple` ($N=2000$), `dense-gelu` (0.950 ± 0.005), `dense-swiglu` (0.949 ± 0.006), `dense-geoglu` (0.940 ± 0.015), and `scrambled-geoglu` (0.934 ± 0.010) all reached ~99.5% token accuracy, and all arms failed compositional generalization on `addprim_jump` (~0% exact match). On 3.1M TinyStories (Table 4), activation-free `dense-geoglu` matched `dense-swiglu` and `scrambled-geoglu` at 3.4× the speed of `scrambled-geoglu`, while `dense-sandwich` trailed by 0.25 PPL even as it reproduced its central-grade suppression (`G0+G3` = 15.7%–16.7% across L1–L5).

| Arm (3.11M params, $\mathrm{Cl}(3,0)$) | Val PPL @ 4.1M | Best Val PPL (49.2M) | Throughput (L4) |
| :--- | :---: | :---: | ---: |
| `dense-geoglu` (activation-free) | 29.08 ± 1.43 | **6.39 ± 0.02** | 482,740 tok/s |
| `dense-swiglu` | 30.55 ± 0.74 | 6.40 ± 0.08 | 619,629 tok/s |
| `scrambled-geoglu` | 28.86 ± 0.34 | 6.40 ± 0.07 | 141,776 tok/s |
| `dense-gelu` | 30.34 ± 1.06 | 6.44 ± 0.01 | 614,690 tok/s |
| `dense-sandwich` | **28.61 ± 0.08** | 6.65 ± 0.01 | 359,497 tok/s |

*Table 4: FFN-only 3.11M TinyStories Nano-LM results across 2 seeds.*

### 4.2 Indefinite Spacetime Signatures $\mathrm{Cl}(p, q)$

To test whether metric signature matters beyond head dimension $D = 16$, we compared all four 4D Clifford signatures—Euclidean $\mathrm{Cl}(4,0)$, Minkowski $\mathrm{Cl}(3,1)$, mostly-minus spacetime $\mathrm{Cl}(1,3)$, and neutral $\mathrm{Cl}(2,2)$—against `dense-swiglu`, $\mathrm{Cl}(3,0)$, and `scrambled[D=16]` on `s5_seq` and `oh_pose` ($N=2500$, 3 seeds, `results/phase3_spacetime/seq/report.md`).

| Architecture & Signature | Matrix Algebra | Params | `s5_seq` Test Final | `oh_pose` Test Final | Mean Time (s) |
| :--- | :--- | ---: | :---: | :---: | ---: |
| `dense-swiglu` | Diagonal (1D) | 157,556 | 0.820 ± 0.074 | 0.873 ± 0.103 | 6.6 |
| `geoglu[Cl(3,0)]` | $M_2(\mathbb{C})$ (8D) | 156,392 | 0.878 ± 0.100 | 0.891 ± 0.097 | 9.3 |
| `geoglu[Cl(4,0)]` | $M_2(\mathbb{H})$ (16D, Euclidean) | 161,048 | 0.837 ± 0.096 | 0.818 ± 0.088 | 7.9 |
| **`geoglu[Cl(3,1)]`** | **$M_4(\mathbb{R})$ (16D, Minkowski)** | 161,048 | **0.967 ± 0.037** | 0.853 ± 0.057 | 8.6 |
| `geoglu[Cl(1,3)]` | $M_2(\mathbb{H})$ (16D, STA) | 161,048 | 0.934 ± 0.021 | 0.898 ± 0.032 | 8.0 |
| `geoglu[Cl(2,2)]` | $M_4(\mathbb{R})$ (16D, Neutral) | 161,048 | 0.933 ± 0.031 | 0.899 ± 0.087 | 8.4 |
| `scrambled[D=16]` | Non-associative (16D) | 161,048 | 0.711 ± 0.126 | **0.918 ± 0.102** | 8.3 |

*Table 5: Comparison of 4D Clifford signatures on `s5_seq` and `oh_pose` ($N=2500$, 3 seeds).*

On `s5_seq`, all three indefinite 4D signatures outperform Euclidean $\mathrm{Cl}(4,0)$ (0.837) and `scrambled[D=16]` (0.711), led by $\mathrm{Cl}(3,1)$ at 0.967 ± 0.037. Notably, $\mathrm{Cl}(1,3)$ beats $\mathrm{Cl}(4,0)$ on both tasks (0.934 vs. 0.837 on `s5_seq`; 0.898 vs. 0.818 on `oh_pose`) even though both algebras are abstractly isomorphic to $M_2(\mathbb{H})$. Because they differ only in how basis coordinates map onto compact rotation planes versus hyperbolic boost planes, this separation points to the indefinite coordinate basis—and, for $\mathrm{Cl}(3,1)$, the real $M_4(\mathbb{R})$ representation matching $S_5$'s 4D real standard irrep—rather than algebra dimension alone. On `oh_pose`, however, `scrambled[D=16]` (0.918 ± 0.102) still matches or exceeds every Clifford FFN signature, reinforcing that FFN-only associativity is not uniformly better for 3D pose tracking at this data size.

On 3.1M TinyStories (`results/phase3_tinystories_spacetime/report.md`), FFN-only 16D capacity favored `scrambled-geoglu[Cl(4,0)]` slightly in final PPL (6.36 ± 0.01 vs. 6.39 for $\mathrm{Cl}(3,0)$/$\mathrm{Cl}(4,0)$/$\mathrm{Cl}(1,3)$ and 6.42 for $\mathrm{Cl}(3,1)$), albeit at 3.1×–4.8× lower throughput (97K vs. 305K–467K tok/s). This motivated moving the geometric product out of the FFN and into attention, where tokens actually compose across sequence positions.

---

## 5. Balanced-Gated Clifford Attention

### 5.1 $O(T)$ Bilinear Attention Composition & the Copy-Head Conflict

Standard causal self-attention computes a linear average of attended values, $C_t = \sum_{s \le t} \alpha_{t,s} V_s$. Because the geometric product is bilinear, left-multiplying $C_t$ by the RMS-normalized query multivector $\hat{Q}_t$ distributes across every attended value:
$$\hat{Q}_t \star C_t \;=\; \hat{Q}_t \star \left(\sum_{s \le t} \alpha_{t,s} V_s\right) \;=\; \sum_{s \le t} \alpha_{t,s}\, (\hat{Q}_t \star V_s).$$

This yields an exact query-conditioned non-commutative transformation of attended values in $O(T)$ time and zero extra parameters while keeping FlashAttention intact. In multi-head models where attention `head_dim` exceeds the multivector dimension $D$ (for example, `head_dim = 64` in our 50M and 124M GPTs), each attention head is partitioned into $64 / 16 = 4$ independent $\mathrm{Cl}(3,1)$ multivectors (`num_mvs = d_model // 16`), and $\hat{Q}_t$ is taken from the pre-RoPE, pre-QK-Norm query projection so the geometric operator remains position-invariant while attention logits still use QK-Norm and RoPE.

Moving the Clifford product into attention produced the clearest separation on group sequences (`results/phase4_attn/seq/report.md`, fixed `SwiGLU` FFN, $N=2500$, 3 seeds):

| Attention Architecture (`+ swiglu` unless noted) | Params | `s5_seq` ID ($L=4$) | `oh_pose` ID ($L=4$) | `s5_seq` / `oh_pose` OOD ($L=6$) |
| :--- | ---: | :---: | :---: | :---: |
| `std + swiglu` | 157,556 | 0.926 ± 0.060 | 0.836 ± 0.049 | 0.024 / 0.030 |
| `diag-gate + swiglu` | 157,556 | 0.945 ± 0.024 | 0.997 ± 0.005 | 0.033 / 0.063 |
| `scrambled[Cl(3,0)] + swiglu` | 157,556 | 0.854 ± 0.103 | 0.998 ± 0.004 | 0.026 / 0.069 |
| `scrambled[Cl(4,0)] + swiglu` | 157,556 | 0.817 ± 0.062 | **1.000 ± 0.001** | 0.035 / 0.073 |
| `geo[Cl(3,0)] + swiglu` | 157,556 | 0.993 ± 0.011 | 0.998 ± 0.003 | 0.032 / 0.053 |
| **`geo[Cl(3,1)] + swiglu`** | 157,556 | **1.000 ± 0.001** | **1.000 ± 0.000** | 0.031 / 0.037 |
| `geo-rope[Cl(3,1)] + geoglu[Cl(3,1)]` | 160,700 | 0.944 ± 0.009 | 0.958 ± 0.006 | **0.074 / 0.095** |

*Table 6: Ungated Clifford attention on `s5_seq` and `oh_pose` ($N=2500$, 3 seeds).*

At exact parameter parity (157,556 params), `geo[Cl(3,1)] + swiglu` solves both `s5_seq` (1.000 ± 0.001) and `oh_pose` (1.000 ± 0.000), whereas non-associative `scrambled` attention degrades `s5_seq` to 0.817–0.854 (below standard attention's 0.926) and 1D `diag-gate` reaches 0.945. We also tested a $\mathrm{Spin}(3)$ relative-position rotor (`CliffordRotorPosEnc` with $O(T)$ value parallel transport, `geo-rope`), but while it raised OOD length-6 accuracy above chance (0.074 / 0.095 vs. 0.024 / 0.030; chance is 0.008 / 0.021), >90% error still represents near-complete OOD failure, and it lowered in-distribution accuracy to 0.944 / 0.958 at 2.5× the training time. We therefore kept standard RoPE for language modeling.

On 3.1M TinyStories (`results/phase4_tinystories_attn/report.md`), however, ungated $\hat{Q}_t \star C_t$ exposed a clear architectural limitation. Although it learned faster early on (26.66 vs. 29.67 PPL at 4.1M tokens), it converged +0.04–0.05 PPL worse than standard attention (6.46–6.47 vs. 6.42). Without an additive $C_t$ passthrough, an induction head that wants to copy an attended token verbatim must simultaneously orient $Q_t$ to match key $K_s$ *and* keep $Q_t$ near the scalar multiplicative identity $1$. Consistent with this interference, `sandwich[Cl(3,0)]` attention on TinyStories L0–L1 suppressed `[Q, C]` non-commutativity below random (0.397 vs. 0.431) and shifted `context` into scalars (`G0` = 0.194 vs. 0.125)—the opposite of its behavior on `oh_pose` (`G0+G3` = 9.2%, `[Q, C]` = 0.472).

### 5.2 Balanced Sigmoid Gating

Adding a zero-initialized residual $C_t + \alpha_m (\hat{Q}_t \star C_t)$ ($\alpha_m^{(0)} = 0$) failed on group sequences, trapping optimization near the linear-attention solution (0.887 on `s5_seq`, 0.853 on `oh_pose`; `results/phase4c_gated_attn/seq/report.md`). Replacing it with a convex sigmoid gate initialized at 0.5 resolved both optimization and copy-head interference:
$$O_t^{(m)} \;=\; \frac{(1 - g_m)\, C_t^{(m)} + g_m\, \bigl(\hat{Q}_t^{(m)} \star C_t^{(m)}\bigr)}{\sqrt{(1 - g_m)^2 + g_m^2}}, \qquad g_m = \sigma(\gamma_m), \quad \gamma_m^{(0)} = 0,$$
where $m \in \{1, \dots, M\}$ indexes multivectors (`num_mvs = d_model // D`). Because $C_t^{(m)}$ and $\hat{Q}_t^{(m)} \star C_t^{(m)}$ have matched unit-scale coordinate variance at initialization, dividing by $\sqrt{(1 - g_m)^2 + g_m^2}$ preserves output variance whenever the two branches are uncorrelated (such as at initialization), while providing equal gradient flow to both paths on Step 1. (Note that if $\hat{Q}_t$ later aligns with the scalar identity so $\hat{Q}_t \star C_t \approx \pm C_t$, the branches become correlated and the denominator no longer holds variance strictly constant; we return to this in §7.1.)

| Arm (Balanced Sigmoid Gate) | `s5_seq` ($N=2500$, 3 seeds) | `oh_pose` ($N=2500$, 3 seeds) | TinyStories Val PPL (49.2M, 2 seeds) | TinyStories Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| `std + swiglu` | 0.929 ± 0.063 | 0.826 ± 0.061 | 6.41 ± 0.03 | 1.8582 ± 0.0046 |
| `diag-res-gate + swiglu` | 0.929 ± 0.044 | 0.999 ± 0.001 | 6.35 ± 0.04 | 1.8481 ± 0.0056 |
| `scrambled-gate[Cl(3,0)] + swiglu` | 0.827 ± 0.104 | 0.998 ± 0.001 | 6.40 *(1 seed)* | 1.8557 |
| `scrambled-gate[Cl(4,0)] + swiglu` | 0.838 ± 0.082 | 0.985 ± 0.025 | 6.38 ± 0.04 | 1.8525 ± 0.0062 |
| `geo-gate[Cl(3,0)] + swiglu` | 0.993 ± 0.005 | 0.999 ± 0.002 | 6.35 ± 0.02 | 1.8478 ± 0.0033 |
| **`geo-gate[Cl(3,1)] + swiglu`** | **0.999 ± 0.002** | **0.999 ± 0.001** | **6.33 ± 0.01** | **1.8455 ± 0.0011** |
| `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` | 0.997 ± 0.003 | **1.000 ± 0.001** | 6.37 ± 0.01 | 1.8506 ± 0.0015 |

*Table 7: Balanced-gated Clifford attention on group sequences (`results/phase4c_gated_attn/seq_balanced/report.md`) and 3.1M TinyStories (`results/phase4c_tinystories_gated_attn/report.md`).*

Balanced gating retained 0.999 accuracy on both `s5_seq` and `oh_pose` (with every head pushing $g_m > 0.50$, rising monotonically from 0.53 to 0.64 with depth) while turning TinyStories from a +0.04 PPL deficit into a -0.08 PPL improvement over `std + swiglu` (6.33 ± 0.01 vs. 6.41 ± 0.03). Caution is warranted in comparing the top gated arms at this scale: TinyStories used only 2 seeds per arm, and seed 2 of `diag-res-gate` (6.32 PPL / 1.8442 loss) outperformed both seeds of `geo-gate[Cl(3,1)]` (6.34 / 6.33), so the 0.0026-nat mean gap between `geo-gate[Cl(3,1)]` and `diag-res-gate` is within seed noise. Mechanistically, however, balanced gating worked exactly as intended: on TinyStories, heads split cleanly at head boundaries into copy-leaning heads ($g_h \approx 0.38$–0.43) and composition-leaning heads ($g_h \approx 0.50$–0.53).

---

## 6. Scaling to 50M and 124M Language Models

We integrated the native orthonormal $M_4(\mathbb{R})$ kernel and balanced-gated attention into a modern decoder-only Transformer (`CliffordGPT`, `src/gdnn/gpt.py`) with RoPE, RMSNorm, QK-Norm, FlashAttention, and weight-tied GPT-2 BPE embeddings (`vocab = 50,304`, `ctx = 1024`). Because 50M and 124M pretraining runs are single-seed due to compute constraints, we treat small validation differences carefully and pair loss curves with mechanistic probes and ablations.

### 6.1 50M FineWeb-Edu (500M Tokens)

We first trained four 51.5M-parameter models ($d=512, L=8, H=8, d_{\text{ff}}=1408$, 32 multivectors/layer) for 500M tokens on FineWeb-Edu (`results/phase5_fineweb_50m/report.md`, `deep_probes/summary.md`).

| Arm (51.46M params) | Best Val Loss | Best Val PPL | Steady Tok/s (L4) | Ind. Copy Acc | Corr($g_h$, Ind) | Diag. Prose PPL | L7 Eff. Rank |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `std-swiglu` | 3.7449 | 42.30 | 72,407 | 71.7% | — | — | 95.9 |
| `diag-swiglu` | **3.7153** | **41.07** | 71,171 | 84.9% | -0.8155 | 17.42 | 95.7 |
| `sta-swiglu` | 3.7206 | 41.29 | 69,333 | **86.1%** | **-0.8896** | **15.73** | **98.5** |
| `sta-full` (activation-free) | 3.7781 | 43.73 | 65,184 | 78.9% | -0.7585 | 19.97 | 93.2 |

*Table 8: 50M FineWeb-Edu results (500M tokens, single seed). `sta-swiglu` and `diag-swiglu` have exact parameter parity (51,455,744 params; +256 gate scalars over `std-swiglu`).*

Both gated-attention models beat `std-swiglu` by more than 1.0 PPL at 95.8%–98.3% of standard throughput, with 1D `diag-swiglu` leading `sta-swiglu` by 0.0053 nats (0.22 PPL). Replacing the `SwiGLU` FFN with activation-free `GeoGLU` (`sta-full`) cost 0.0575 nats relative to `sta-swiglu`, indicating that piecewise-thresholded FFN gating remains helpful in large-vocabulary language modeling even when attention uses Clifford composition. Deep probing of `sta-swiglu` revealed two notable signatures: head-averaged gates $g_h$ anti-correlated with induction scores at $r = -0.8896$ (identifying the exact top-5 induction heads out of 64 via lowest $g_h \in [0.360, 0.445]$), and Layer-0 query energy concentrated at 66.5% in the Grade-0 scalar identity (10.6× the 6.25% isotropic baseline) before decaying to 18.7% in Layer 7, while `std` and `diag` remained flat at 5%–7%.

### 6.2 50M Code + Math + Prose (8 Arms) & Query-Basis Interference

To evaluate symbolic and structured text alongside prose, we built a balanced pretraining mixture—30% FineWeb-Edu, 35% CodeParrot Python, and 35% FineMath-4+—with three disjoint held-out validation splits (`results/phase5b_codemath_50m/`). Across eight 50M × 500M arms, we tested **token-conditioned gating** $g_m(x_t) = \sigma(W_g x_t + b_g)$ (zero-initialized so Step 0 is identically 0.5; adds 131K params / +0.25% at 50M), shared-query 3-way simplex hybrids (`Copy + Diag + Cl(3,1)` on one shared $Q$), and a **disjoint head-split** control assigning 4 heads (`H0–H3`) to `diag-tok` and 4 heads (`H4–H7`) to `sta-tok` inside every layer.

| Rank | Arm (50M × 500M) | Params | Mix Loss | Val Prose | Val Code | Val Math | Ind. Copy | Py Syntax (8) | Steady Tok/s |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| 1 | **`diag-tok-swiglu`** | 51.59M | **2.4890** | 3.9615 | **1.2201** | **2.4959** | 94.8% | 100% (+3.05) | 67,577 |
| 2 | `diag-swiglu` | 51.46M | 2.4927 | **3.9613** | 1.2274 | 2.4993 | 94.2% | 88% (+2.35) | 70,854 |
| 3 | `headsplit-tok-swiglu`* | 51.59M | 2.4953 | 3.9677 | 1.2270 | 2.5016 | **94.9%** | 100% (+3.02) | 69,301 |
| 4 | `sta-tok-swiglu` | 51.59M | 2.4996 | 3.9704 | 1.2316 | 2.5070 | **94.9%** | 100% (+3.17) | 69,196 |
| 5 | `sta-swiglu` | 51.46M | 2.5008 | 3.9722 | 1.2324 | 2.5079 | 93.4% | 88% (+2.47) | 69,462 |
| 6 | `std-swiglu` | 51.46M | 2.5104 | 3.9867 | 1.2355 | 2.5200 | 93.4% | 100% (+2.55) | 72,420 |
| 7 | `hybrid-swiglu` *(shared $Q$)* | 51.46M | 2.5125 | 3.9899 | 1.2371 | 2.5214 | 92.0% | 100% (+2.92) | 64,066 |
| 8 | `hybrid-tok-swiglu` *(shared $Q$)* | 51.85M | 2.5136 | 3.9914 | 1.2369 | 2.5236 | 92.7% | 100% (+3.14) | 64,018 |

*Table 9: 8-arm 50M × 500M Code+Math+Prose comparison (`results/phase5b_codemath_50m/report.md`, `probes/summary.md`). \*`headsplit-tok-swiglu` was trained on a regenerated val shard and evaluated offline on the exact locked 1.31M-token validation split shared by the other seven arms (reproducing `diag-tok-swiglu` to 0.00002 nats).*

Three findings stand out from the 50M mixture study:
1. **Token-conditioned gating helps both standalone families.** Allowing $g_m(x_t)$ to vary per token improved both `diag` (2.4927 to 2.4890) and `sta` (2.5008 to 2.4996) across all three domains and lifted small-probe Python syntax from 7/8 to 8/8. In `sta-tok-swiglu`, gates dropped toward copy (~0.41) on repeated math symbols and operators (`' B'`, `' ='`, `' +'`) and rose toward composition (~0.53–0.57) on structural boundaries (`'\n'`, `':'`, `')'`).
2. **Domain-stratified higher-grade usage.** Both `sta-swiglu` and `sta-tok-swiglu` shifted query energy away from the scalar identity and into non-commutative higher grades on more formal domains: mean `G0` across L0–L7 followed `Code` (0.284) < `Math` (0.336) < `Prose` (0.383) in `sta-tok-swiglu`.
3. **Query-basis interference in shared-query hybrids.** Blending 1D Hadamard gating and $\mathrm{Cl}(3,1)$ multiplication on a single shared query tensor (`hybrid-swiglu`, `hybrid-tok-swiglu`) performed worse than standard GPT (2.5125–2.5136 vs. 2.5104). Inspecting `G0` explains why: 1D Hadamard gating favors isotropic coordinate distributions (`G0 ≈ 0.06`), whereas $\mathrm{Cl}(3,1)$ pushes early queries toward the scalar identity (`G0 ≈ 0.54–0.61` in L0–L1). Pulling the same query vector in conflicting directions cut `G0` roughly in half (0.157–0.217). Splitting the two mechanisms onto disjoint heads within the same layer (`headsplit-tok-swiglu`) eliminated the interference completely: `H0–H3` stayed isotropic (`G0` = 0.066–0.071) while `H4–H7` recovered full domain-stratified $\mathrm{Cl}(3,1)$ geometry (`Code` 0.304 < `Math` 0.363 < `Prose` 0.409, peaking at 0.69 in L1 Prose). Loss improved from #8 (2.5136) to #3 (2.4953)—essentially the linear midpoint of `diag-tok` (2.4890) and `sta-tok` (2.4996).

### 6.3 Scaling to 124M GPT-2 Small (2.5B Tokens)

Because disjoint head-splitting linearly interpolated `diag-tok` and `sta-tok` at 50M, we scaled the three standalone architectures—`std-swiglu` (123.59M), `diag-tok-swiglu` (124.03M), and `sta-tok-swiglu` (124.03M, exact iso-parameter with `diag-tok`)—to GPT-2 Small ($L=12, d=768, H=12, d_{\text{ff}}=2048$, 48 multivectors/layer, `ctx=1024`) and trained each for 2.50B tokens (9,536 steps, cosine LR `6e-4 -> 6e-5`, locked 1.31M-token validation split) on the same 30/35/35 Prose/Code/Math mixture (`results/phase6_codemath_124m/`).

| Arm (124M × 2.5B) | Val Mix (PPL) | Val Prose | Val Code | Val Math | HellaSwag (2K) | Ind. Copy | 60-Probe | Py Var (15) | Math Alg (15) | Non-Comm (10) | Multi-Hop (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `std-swiglu` (123.59M) | 2.0863 (8.05) | 3.4281 | 0.9590 | 2.0633 | 32.6% | 95.9% | 40/60 (66.7%) | 5/15 (-0.22) | 12/15 (+2.14) | 5/10 (-0.44) | 6/8 (+0.86) |
| **`diag-tok-swiglu`** (124.03M) | **2.0725 (7.94)** | **3.4116** | **0.9511** | **2.0460** | **32.7%** | 94.9% | **41/60 (68.3%)** | **7/15** (-0.11) | 11/15 (+1.72) | 4/10 (-0.76) | **7/8** (+1.02) |
| `sta-tok-swiglu` (124.03M) | 2.0764 (7.98) | 3.4175 | 0.9529 | 2.0506 | 31.9% | **96.4%** | **41/60 (68.3%)** | 6/15 (-0.10) | **12/15** (+2.02) | **5/10** (-0.06) | 6/8 (+0.99) |

*Table 10: Final 124M × 2.5B validation loss, HellaSwag (`acc_norm`, 2,000 examples), synthetic induction copying (`n_seqs=48, half_len=40`), and diagnostic 60-item forced-choice probes (exact `k/N` counts and mean log-probability margins; all three models scored 12/12 on Python syntax with margins +4.75 to +4.93). Final-layer (`L11`) linear CKA between all model pairs was 0.951–0.961.*

Both token-gated models beat standard GPT (`std-swiglu`, 8.05 PPL) and break below 8.0 PPL (`diag-tok` 7.94, `sta-tok` 7.98), with `diag-tok-swiglu` retaining the lead in overall validation loss (-0.0039 nats ahead of `sta-tok`, -0.0138 ahead of `std`). Compared to 50M / 500M tokens, the absolute validation gap between `sta-tok` and `diag-tok` narrowed by 2.7× overall (0.0106 to 0.0039 nats; 2.2× relative to base loss) and by 6.4× on Python code (0.0115 to 0.0018 nats; 5.1× relative), where `sta-tok` led `diag-tok` at 14 of 24 training checkpoints. Because overall loss also drops with scale (`diag-tok`'s advantage over `std` likewise compressed 1.55×, from 0.0214 to 0.0138 nats) and both scales are single-seed, we treat this narrowing as an encouraging scaling trend rather than proof of an eventual crossover.

On the 60-item forced-choice probe suite, accuracy differences across models are within 1–2 items and should be read as diagnostic rather than statistically decisive: all three models score below 50% binary chance on Python variable tracking (5/15 to 7/15) and at or below 50% chance on non-commutative order tracking (4/10 to 5/10, all with negative mean logit margins, though `sta-tok`'s margin of -0.06 is less negative than `diag-tok`'s -0.76). Where `sta-tok` separates more reliably is synthetic exact induction copying (96.4% vs. 94.9% for `diag-tok` and 95.9% for `std`).

---

## 7. Mechanistic Structure & Causal Gate Interventions at 124M

### 7.1 Emergent Three-Stage Depth Organization

Inspecting layer-wise gate values $g(x_t)$ and $\mathrm{Cl}(3,1)$ blade energies across all 12 layers reveals a structured three-stage depth profile (`results/phase6_codemath_124m/deep_probes/summary.md`):

| Layer | Depth Band | Mean $g(x_t)$ | `G0` Scalar | `G1` 4-Vec | `G2` Bivec | `G3` Trivec | `G4` Pseudo | Coord. Boost Ratio |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L0 | Early conditioning | 0.496 | **0.816** | 0.052 | 0.073 | 0.047 | 0.011 | 0.487 |
| L1 | Early conditioning | 0.527 | **0.666** | 0.091 | 0.138 | 0.086 | 0.019 | 0.496 |
| L2 | Early conditioning | 0.525 | 0.488 | 0.125 | 0.222 | 0.134 | 0.032 | 0.507 |
| L3 | Early conditioning | 0.510 | 0.437 | 0.145 | 0.251 | 0.136 | 0.030 | 0.466 |
| L4 | Early conditioning | 0.493 | 0.324 | 0.184 | 0.284 | 0.172 | 0.037 | 0.522 |
| L5 | Mid copy corridor | **0.444** | 0.266 | 0.183 | 0.307 | 0.198 | 0.047 | 0.500 |
| L6 | Mid copy corridor | **0.453** | 0.377 | 0.160 | 0.254 | 0.169 | 0.041 | 0.536 |
| L7 | Mid copy corridor | **0.423** | 0.239 | 0.197 | 0.313 | 0.206 | 0.046 | 0.535 |
| L8 | Late composition | 0.523 | 0.235 | 0.208 | 0.296 | 0.210 | 0.051 | 0.525 |
| L9 | Late composition | **0.609** | 0.249 | 0.202 | 0.305 | 0.205 | 0.040 | 0.531 |
| L10 | Late composition | **0.642** | 0.250 | 0.212 | 0.300 | 0.193 | 0.045 | 0.522 |
| L11 | Late composition | **0.655** | 0.190 | 0.217 | 0.308 | 0.241 | 0.044 | 0.497 |

*Table 11: 12-layer query grade spectrum and mean token gate $g(x_t)$ for `sta-tok-swiglu` on the Math domain snippet. `std-swiglu` and `diag-tok-swiglu` stay flat at `G0` = 0.055–0.062 across all layers.*

Two points of interpretation are important here. First, as the causal interventions in §7.2 confirm, the **three-stage functional division**—early conditioning (L0–L4), a mid-network copy/induction corridor (L5–L7, where $g(x_t)$ dips to 0.423–0.453 and correlates negatively with head induction scores across all 144 heads: $r = -0.6222$ in `sta-tok`, and an even stronger $r = -0.6498$ in `diag-tok`), and late composition (L8–L11, where $g(x_t)$ climbs to 0.655)—is a shared property of **token-gated multiplicative attention**, not unique to Clifford algebra.

Second, what *is* specific to `sta-tok-swiglu` is the spontaneous **Grade-0 scalar concentration** in early layers: Layer 0 places 81.6% of query energy on the scalar identity on Math (80.0% on Prose, 65.0% on Code—up to 13.1× the 6.25% isotropic baseline) while preserving domain stratification across all 12 layers (`Code` 0.351 < `Math` 0.378 < `Prose` 0.426). Careful inspection of the remaining 18.4% non-scalar energy in L0 refutes a naive rotor interpretation: dividing `(G1, G2, G3, G4) = (0.052, 0.073, 0.047, 0.011)` by `0.184` yields `(0.283, 0.397, 0.255, 0.060)`, essentially matching isotropic noise across the 15 non-scalar blades `(4/15, 6/15, 4/15, 1/15) = (0.267, 0.400, 0.267, 0.067)`. Likewise, the coordinate boost ratio stays near the 0.50 random baseline (`0.466–0.536`) throughout the network. Early queries are therefore **scalar-dominated near-identity operators** $Q \approx \alpha \cdot 1 + \varepsilon M$ in $\mathrm{GL}_4(\mathbb{R})$—effectively steering $\hat{Q}_t \star C_t$ close to $\pm C_t$ while retaining small, full-grade perturbations—rather than pure Grade-2 Lorentz bivector generators in $\mathfrak{spin}(3,1)$.

### 7.2 Causal Gate Interventions on Locked Validation Shards

To test whether these depth bands and dynamic gates are causally load-bearing, we ran eight inference-time gate interventions on both `sta-tok-swiglu` and `diag-tok-swiglu` (`src/gdnn/experiments/deep_probe_124m.py`). Domain perplexities were measured on 32,768 tokens per domain (98,304 total tokens) from the locked `val_{code,math,prose}.bin` shards; for `freeze_token_gates`, static per-multivector means were calibrated on a strictly disjoint 16,384-token/domain slice; and synthetic induction copying used the exact `(n_seqs=48, half_len=40)` protocol from Table 10.

| Intervention (`sta-tok` / `diag-tok`) | Mix PPL | Code PPL | Math PPL | Prose PPL | Induction Copy | 60-Probe Acc | Math Alg (15) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 7.21 / 7.18 | 2.79 / 2.80 | 5.66 / 5.62 | 28.99 / 28.73 | **96.4% / 94.9%** | 68.3% / 68.3% | 12/15 / 11/15 |
| `freeze_token_gates` *(out-of-sample means)* | 7.70 / 7.72 | 2.96 / 2.97 | 6.05 / 6.07 | 31.08 / 31.09 | 95.0% / 93.2% | 70.0% / 65.0% | 12/15 / 9/15 |
| `stage1_copy_L0_4` *(L0–4 $g=0$)* | 3879 / 4721 | 3947 / 2453 | 4114 / 3708 | 3549 / 13426 | 0.0% / 0.0% | 50.0% / 45.0% | 9/15 / 9/15 |
| `stage2_compose_L5_7` *(L5–7 $g=1$)* | 215.1 / 84.4 | 54.3 / 20.3 | 424.0 / 119.9 | 486.2 / 294.6 | 0.1% / 1.1% | 45.0% / 48.3% | 6/15 / 5/15 |
| `stage3_copy_L8_11` *(L8–11 $g=0$)* | 11.57 / 16.07 | 4.38 / 6.82 | 9.11 / 12.27 | 47.59 / 59.78 | 88.2% / 79.2% | 65.0% / 60.0% | 9/15 / 11/15 |
| **`top8_ind_compose`** *(8/144 heads $g=1$)* | 18.61 / 19.59 | 7.00 / 7.17 | 22.21 / 24.10 | 47.33 / 49.73 | **0.1% / 0.1%** | 68.3% / 75.0% | 13/15 / 14/15 |
| `all_copy_g0` | 58534 / 18136 | 11053 / 9538 | 77735 / 11306 | 293933 / 66619 | 0.0% / 0.0% | 48.3% / 46.7% | 10/15 / 10/15 |
| `all_compose_g1` | 1392 / 1984 | 457 / 346 | 2006 / 3950 | 3331 / 6808 | 0.0% / 0.0% | 51.7% / 55.0% | 10/15 / 8/15 |

*Table 12: Causal gate interventions on 124M `sta-tok-swiglu` and `diag-tok-swiglu` evaluated on 98,304 locked validation tokens (`results/phase6_codemath_124m/deep_probes/summary.md`).*

The interventions confirm a parallel functional architecture in both gated models:
- **Dynamic per-token gating carries measurable value:** Freezing $g_m(x_t)$ to out-of-sample per-multivector means degrades Mix PPL by +0.49 in `sta-tok` (7.21 to 7.70, +0.066 nats) and +0.54 in `diag-tok` (7.18 to 7.72, +0.072 nats) across all three domains, while lowering synthetic induction copying by 1.4–1.7 percentage points.
- **Depth specialization holds symmetrically across both families:** Forcing L0–L4 to pure copy ($g=0$) destroys language modeling in both models (Mix PPL > 3,800; note this reflects both removing early multiplicative conditioning and shifting activation norms away from the co-adapted scale). Forcing L5–L7 to full composition ($g=1$) eliminates induction copying (0.1% / 1.1%) and raises Mix PPL to 215 / 84. By contrast, disabling composition in L8–L11 (`stage3_copy_L8_11`) leaves copying largely intact (88.2% in `sta-tok`, 79.2% in `diag-tok`) with a much smaller perplexity hit (11.57 / 16.07).
- **8 of 144 heads (5.6%) control verbatim copying:** Setting only the top-8 induction heads to $g=1$ (`top8_ind_compose`) completely eliminates synthetic induction copying (0.1% in both models). On real 1,024-token validation documents, disabling those 8 copy heads damages symbolic domains much more sharply than prose—raising Code PPL 2.5× (2.79 to 7.00) and Math PPL 3.9×–4.3× (5.66 to 22.21; 5.62 to 24.10) versus Prose PPL 1.6×–1.7× (28.99 to 47.33; 28.73 to 49.73)—reflecting how heavily real code and math rely on in-context identifier copying. On the 15-item algebra probe, disabling these copy heads raised accuracy by 1–3 items (12/15 to 13/15 in `sta-tok`, 11/15 to 14/15 in `diag-tok`), hinting at a mild trade-off between verbatim copying and memorized recall that warrants testing on larger benchmarks.

---

## 8. Related Work

**Clifford and Geometric Algebra Neural Networks.** Clifford layers have been developed primarily in equivariant settings for physics, 3D geometry, and PDE modeling: Clifford Neural Layers (Brandstetter et al., 2023), Geometric Clifford Algebra Networks (Ruhe et al., 2023a), Clifford Group Equivariant Neural Networks (Ruhe et al., 2023b), the Geometric Algebra Transformer (GATr; Brehmer et al., 2023), and Lorentz-Equivariant Geometric Algebra Transformers (L-GATr; Spinner et al., 2024), which likewise exploit 4D spacetime algebra $\mathrm{Cl}(1,3)$ / $\mathrm{Cl}(3,1)$. Our work asks a complementary question: rather than enforcing exact $O(p,q)$ or Lorentz equivariance on physical coordinates, what happens when Clifford products replace or augment nonlinearities inside unconstrained, general-purpose language models matched against non-associative bilinear and 1D multiplicative controls?

**Grokking and Group Representations.** Delayed generalization on modular arithmetic and finite groups has been studied extensively (Power et al., 2022; Nanda et al., 2023; Chughtai et al., 2023; Stander et al., 2023). Our finite-group sweep extends this literature by showing a sharp empirical boundary at $d_{\max} \ge 3$ where associative matrix-like geometric squaring separates cleanly from both ReLU/diagonal squaring and variance-matched non-associative bilinear maps.

**Gated Attention and Induction Circuits.** Our `GeoGLU` FFN parallels gated linear units (`SwiGLU`; Shazeer, 2020), while our balanced-gated attention builds on the induction-head picture of in-context copying (Olsson et al., 2022) and recent studies of gated attention outputs, showing directly why an additive linear copy path is necessary in language models and how per-token gates isolate copying into a small subset of mid-layer heads.

---

## 9. Discussion & Limitations

Stepping back across all 9,369 runs, the evidence supports a specific, bounded picture rather than a blanket claim that Clifford algebra supersedes standard layers:

- **Where associative Clifford structure gives a clear advantage:** (1) Single-layer finite-group grokking whenever $d_{\max} \ge 3$, where `gsquare` generalizes at 0.175–0.25 data fraction while ReLU fails and `scrambled` needs 0.30–0.40; (2) sequence composition on `s5_seq` and `oh_pose` when placed in attention (`geo[Cl(3,1)]` reaches 1.000 / 1.000 ungated and 0.999 / 0.999 balanced-gated, outperforming `std`, `diag-gate`, and `scrambled`); and (3) internal algebraic transparency in 50M–124M language models, where native $\mathrm{Cl}(3,1)$ blades expose a strong layer-wise and domain-stratified scalar-identity hierarchy (`Code < Math < Prose`) and explain why shared-query hybrids fail.
- **Where simpler 1D gated controls match or outperform it:** (1) On 50M and 124M pretraining, token-gated 1D Hadamard attention (`diag-tok-swiglu`) achieves the lowest aggregate validation loss (2.4890 vs. 2.4996 at 50M; 2.0725 vs. 2.0764 at 124M) with simpler elementwise compute and displays the exact same three-stage causal gate structure; (2) replacing `SwiGLU` in the FFN with pure bilinear `GeoGLU` (`sta-full`) hurt 50M FineWeb-Edu loss by 0.057 nats; and (3) in FFN-only 3D pose tracking (`oh_pose`), `scrambled[D=16]` matched or beat every Clifford FFN signature.

**Limitations and open questions:**
1. **Single-seed pretraining at 50M and 124M:** While finite-group and small-sequence experiments averaged 2–7 independent seeds, our 50M and 124M runs are single-seed due to compute limits. At 124M, the 0.0039-nat gap between `diag-tok` and `sta-tok` is comparable to seed-to-seed variation observed on TinyStories (0.003–0.006 nats).
2. **Mixed GPU tiers in 124M wall-clock logs:** Resumed Colab chunks for `std-swiglu` and `diag-tok-swiglu` spanned different GPU tiers, so our 124M throughput comparison (88.3%) compares L4 steady-state steps specifically rather than total wall-clock time.
3. **Diagnostic probe size:** Our 60-item forced-choice suite is too small to establish statistically significant reasoning gaps; evaluating fine-tuned 124M checkpoints on standard benchmarks (GSM8K, MBPP, ARC) and testing whether the 50M $\to$ 124M narrowing continues at 350M–1B+ parameters are the clearest next steps.

---

## 10. Reproducibility, Artifacts & References

All source code (`src/gdnn/`), unit tests (`tests/`), benchmarks (`bench/`), markdown experiment reports (`results/`), and the interactive Explorer (`docs/explorer/`) are released under the MIT License.

- **Finite-group grokking:** [`results/fraction/summary.md`](results/fraction/summary.md), [`results/modadd/report.md`](results/modadd/report.md), [`results/s5/report.md`](results/s5/report.md)
- **Sequence FFNs, SCAN & 3.1M TinyStories:** [`results/phase1_sweep/`](results/phase1_sweep/), [`results/phase2_scan/`](results/phase2_scan/), [`results/phase2_tinystories/report.md`](results/phase2_tinystories/report.md)
- **Indefinite signatures & Clifford attention:** [`results/phase3_spacetime/seq/report.md`](results/phase3_spacetime/seq/report.md), [`results/phase4_attn/seq/report.md`](results/phase4_attn/seq/report.md), [`results/phase4c_gated_attn/seq_balanced/report.md`](results/phase4c_gated_attn/seq_balanced/report.md), [`results/phase4c_tinystories_gated_attn/report.md`](results/phase4c_tinystories_gated_attn/report.md)
- **50M & 124M language models and gate interventions:** [`results/phase5_fineweb_50m/`](results/phase5_fineweb_50m/), [`results/phase5b_codemath_50m/`](results/phase5b_codemath_50m/), [`results/phase6_codemath_124m/`](results/phase6_codemath_124m/)

### References

- Brandstetter, J., van den Berg, R., Welling, M., & Gupta, J. K. (2023). Clifford Neural Layers for PDE Modeling. *ICLR 2023*.
- Brehmer, J., de Haan, P., Behrends, S., & Cohen, T. (2023). Geometric Algebra Transformer. *NeurIPS 2023*.
- Chughtai, B., Chan, L., & Nanda, N. (2023). A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations. *ICML 2023*.
- Dorst, L., Fontijne, D., & Mann, S. (2007). *Geometric Algebra for Computer Science*. Morgan Kaufmann.
- Lawson, H. B., & Michelsohn, M.-L. (1989). *Spin Geometry*. Princeton University Press.
- Lounesto, P. (2001). *Clifford Algebras and Spinors* (2nd ed.). Cambridge University Press.
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). Progress Measures for Grokking via Mechanistic Interpretability. *ICLR 2023*.
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., et al. (2022). In-Context Learning and Induction Heads. *Transformer Circuits Thread*.
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. *arXiv:2201.02177*.
- Ruhe, D., Gupta, J. K., de Keninck, S., Welling, M., & Brandstetter, J. (2023a). Geometric Clifford Algebra Networks. *ICML 2023*.
- Ruhe, D., Brandstetter, J., & Forré, P. (2023b). Clifford Group Equivariant Neural Networks. *NeurIPS 2023*.
- Shazeer, N. (2020). GLU Variants Improve Transformer. *arXiv:2002.05202*.
- Spinner, J., Bresó, V., de Haan, P., Plehn, T., Thaler, J., & Brehmer, J. (2024). Lorentz-Equivariant Geometric Algebra Transformers for High-Energy Physics. *NeurIPS 2024*.
- Stander, D., Yu, Q., Fan, H., & Biderman, S. (2023). Grokking Group Multiplication with Cosets. *ICML 2024*.

### Citation

```bibtex
@misc{horbal2026geometricdnn,
  author       = {Horbal, Miroslaw},
  title        = {Spacetime Clifford Algebra in Neural Networks: From Finite-Group Grokking to 124M-Parameter Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/beegieb/geometric-dnn}}
}
```
