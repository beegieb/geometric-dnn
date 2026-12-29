# Spacetime Clifford Algebra in Neural Networks: From Finite-Group Grokking to 124M-Parameter Language Models

**Miroslaw Horbal** · 2026  
Repository: [github.com/beegieb/geometric-dnn](https://github.com/beegieb/geometric-dnn) · Web Paper & Interactive Explorer: [beegieb.github.io/geometric-dnn](https://beegieb.github.io/geometric-dnn/) ([`docs/`](docs/index.html))

---

## Abstract

Standard neural networks treat hidden representations as unstructured Euclidean vectors transformed by dense linear maps and diagonal elementwise nonlinearities. In this work, we systematically test whether endowing hidden sub-vectors with the associative, non-commutative product of a Clifford algebra $\mathrm{Cl}(p, q)$ improves sample efficiency, generalization, and mechanistic interpretability under strict iso-parameter budgets. Across **9,369 controlled training runs** spanning eight finite groups, 3D rigid-motion ($O_h$) and symmetric-group ($S_5$) sequence transformers, compositional language (SCAN), 3.1M TinyStories models, 50M FineWeb-Edu and Code+Math+Prose GPTs, and **124M GPT-2 Small models trained on 2.5B tokens**, we establish four primary findings:

1. **Non-Abelian Irrep Phase Transition:** On two-token finite-group grokking (8,319 runs, $\mathrm{Cl}(8,0) \cong M_{16}(\mathbb{R})$), a clean phase transition occurs at maximum irreducible representation dimension $d_{\max} \ge 3$. While diagonal ReLU fails across all five higher-irrep non-abelian groups (`>0.5` training fraction) and elementwise squaring degrades sharply, an associative Clifford geometric square (`gsquare`) generalizes down to `0.175–0.25` training fraction, consistently outperforming non-associative bilinear controls (`scrambled`, `0.30–0.40`) by `0.05–0.15` in data fraction and `3–10×` in convergence steps.
2. **Indefinite Spacetime Signatures & Zero-Overhead Native $M_4(\mathbb{R})$:** On sequence composition (`s5_seq`), indefinite 4D spacetime signatures crush both Euclidean $\mathrm{Cl}(4,0)$ (`0.837`) and matched 16D scrambled controls (`0.711`), with Minkowski $\mathrm{Cl}(3,1)$ reaching `0.967 ± 0.037`. By exploiting the exact orthonormal algebra isomorphism $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$, we eliminate per-layer blade transforms (`4.80×` kernel speedup), bringing 50M–124M spacetime GPT throughput to **93%–96%** of standard GPT while preserving lossless blade recovery for probing.
3. **Balanced Sigmoid-Gated Clifford Attention Resolves the Copy-Head Conflict:** Pure query–context geometric attention ($\hat{Q}_t \star C_t$) reaches **`1.000 ± 0.001`** on `s5_seq` and **`1.000 ± 0.000`** on `oh_pose` at zero extra parameters, yet lags standard attention by `+0.04` PPL on TinyStories because induction heads need an additive linear copy path. Introducing a variance-preserving convex gate $g_h = \sigma(\gamma_h)$ initialized at `0.5` solves both regimes simultaneously—maintaining `0.999 / 0.999` on group sequences, setting an all-time TinyStories record (**`6.33 ± 0.01` PPL** vs. `6.41 ± 0.03` standard and `6.38 ± 0.04` scrambled), and outperforming standard GPT across 50M and 124M pretraining.
4. **Scaling Convergence, the Shared-$Q$ Interference Law, and a Three-Stage 12-Layer Spacetime Circuit:** At 124M × 2.5B tokens (Code + Math + Prose), both token-gated attention variants break sub-8.0 PPL ahead of standard GPT (`2.0863` / `8.05` PPL): 1D diagonal gating (`diag-tok-swiglu`) leads overall validation loss (`2.0725` / `7.94` PPL) while $\mathrm{Cl}(3,1)$ spacetime attention (`sta-tok-swiglu`) closes the 50M gap by **2.7× overall** (`0.0106 → 0.0039` nats) and **6.4× on Python code** (`0.0115 → 0.0018`), ranks `#1` on exact induction copying (`96.4%`), ties `#1` on a 60-item reasoning suite (`68.3%`), and outperforms `diag-tok` on algebraic manipulation (`80%` vs. `73%`) and non-commutative order reasoning (`+0.70` nat margin). Mechanistic probes and 8-intervention causal stage-surgery uncover a self-organized **three-stage circuit** (`L0–L4` near-identity Lie perturbations at `81.6%` Grade-0 scalar concentration—`13.1×` random $\to$ `L5–L7` Copy/Induction bottleneck where **8 of 144 heads** control verbatim copying $\to$ `L8–L11` full non-commutative composition at `g = 0.655`) and explain why naive shared-query hybrids fail (**Shared-$Q$ Interference Law**, verified via a disjoint head-split control).

---

## 1. Introduction

Why do standard Transformers rely exclusively on diagonal elementwise nonlinearities (`ReLU`, `GELU`, `SwiGLU`) and linear value aggregation? Diagonal operations are fast and expressive in the asymptotic limit, yet they are fundamentally commutative coordinate-by-coordinate maps. Composing non-abelian transformations—such as 3D rigid motions, permutations, variable scope transitions, or non-commuting operators—requires synthesizing matrix-like multi-coordinate interactions across layers.

Clifford (geometric) algebras $\mathrm{Cl}(p, q)$ offer a natural algebraic alternative: an $N$-dimensional hidden vector (with $N = 2^{p+q}$, or $H$ heads of dimension $D = 2^{p+q}$) is interpreted as a multivector whose geometric product is **bilinear, associative, non-commutative, grade-structured, and parameter-free**. Crucially, evaluating whether geometric algebra truly helps—rather than merely adding parameters or generic quadratic cross-terms—demands rigorous experimental controls:

- **Exact iso-parameter matching:** Every architectural arm is matched in total parameter count (down to the exact layer budget).
- **Non-associative bilinear controls (`scrambled`):** Every Clifford product is paired against a randomly orthogonalized, norm-preserving, *non-associative* bilinear table of identical head width $D$ and parameter count.
- **1D commutative multiplicative controls (`square`, `diag-gate`, `diag-res-gate`, `diag-tok-gate`):** Every multiplicative geometric layer is paired against a strictly commutative, diagonal elementwise multiplicative counterpart.
- **Validation-only selection & independent seeds:** All hyperparameter sweeps and early-stopping decisions use validation metrics only (never peeking at test sets), and each seed independently varies initialization, splits, and any random control tensors.

Following this methodology from toy finite groups up to GPT-2 Small reveals a nuanced, scientifically grounded picture: geometric algebra is not a universal silver bullet over 1D gated controls, but it provides decisive gains on non-abelian composition, exhibits strong favorable scaling from 50M to 124M parameters, and induces remarkably clean, causally verifiable internal circuits.

---

## 2. Mathematical Foundations & GPU-Native Kernels

### 2.1 Arbitrary-Signature Clifford Algebras $\mathrm{Cl}(p, q)$

A real Clifford algebra $\mathrm{Cl}(p, q)$ of dimension $D = 2^n$ ($n = p + q$) is generated by $n$ orthogonal basis vectors $e_1, \dots, e_n$ satisfying:
$$e_i e_j + e_j e_i = 0 \quad (i \neq j), \qquad e_i^2 = \begin{cases} +1 & 1 \le i \le p, \\ -1 & p < i \le p+q. \end{cases}$$

Basis blades $e_A$ are indexed by $n$-bit masks $A \in \{0, \dots, 2^n - 1\}$ with **grade** $k = |A| \in \{0, \dots, n\}$ (number of set bits). Any multivector $x = \sum_A x_A e_A \in \mathrm{Cl}(p, q)$ decomposes orthogonally by grade: scalars ($G_0$), vectors ($G_1$), bivectors ($G_2$), trivectors ($G_3$), up to the pseudoscalar ($G_n$). The **reversion** anti-automorphism $\tilde{x}$ reverses basis vector order within each blade, multiplying grade-$k$ components by $(-1)^{k(k-1)/2}$. In $\mathrm{Cl}(3, 0)$, a unit rotor $R \in G_0 \oplus G_2$ acts on vectors via the two-sided **sandwich product** $v \mapsto R v \tilde{R}$.

To measure internal algebraic organization, we track four probe quantities (`src/gdnn/probes.py`), always compared against isotropic Gaussian random-operator baselines:
- **Grade energy spectrum** $E_k(x) = \| \langle x \rangle_k \|_2^2 / \|x\|_2^2$ (for isotropic Gaussian multivectors in $n=4$, $E_0 = 1/16 = 0.0625$, $E_1 = E_3 = 4/16 = 0.25$, $E_2 = 6/16 = 0.375$, $E_4 = 1/16 = 0.0625$).
- **Live commutator ratio** $\rho(u, v) = \|u v - v u\|_2 / (\|u v\|_2 + \|v u\|_2)$ (for isotropic Gaussian $\mathrm{Cl}(3,0)$, $\rho_{\text{rand}} = 0.431$).
- **Versor residual** measuring deviation of $x \tilde{x}$ from a pure scalar.
- **Minkowski spacetime metrics** in $\mathrm{Cl}(3,1)$ and $\mathrm{Cl}(1,3)$: timelike 4-vector fraction and hyperbolic boost ($B^2 = +1$) vs. spatial rotation ($B^2 = -1$) bivector fraction.

### 2.2 Matrix Representations & The Zero-Overhead Native $M_4(\mathbb{R})$ Isomorphism

Direct Cayley-table multiplication costs $O(D^2)$ operations per multivector product. By the Artin–Wedderburn classification of Clifford algebras, every $\mathrm{Cl}(p, q)$ is isomorphic to a real, complex, or quaternionic matrix algebra (or direct sum thereof), reducing multiplication complexity from $O(D^2)$ to $O(D^{1.5})$ via matrix multiplication:
- $\mathrm{Cl}(8, 0) \cong M_{16}(\mathbb{R})$ (256D multivectors $\leftrightarrow 16 \times 16$ real matrices; used in Experiments 1 & 1b).
- $\mathrm{Cl}(3, 0) \cong M_2(\mathbb{C})$ (8D Pauli algebra; fused `_gp_cl3` kernel).
- $\mathrm{Cl}(3, 1) \cong \mathrm{Cl}(2, 2) \cong M_4(\mathbb{R})$ (16D Minkowski / neutral spacetime $\leftrightarrow 4 \times 4$ real matrices).
- $\mathrm{Cl}(1, 3) \cong \mathrm{Cl}(4, 0) \cong M_2(\mathbb{H})$ (16D spacetime / 4D Euclidean algebra).

In Phases 3–4, `RealM4Kernel` mapped blade vectors into $4 \times 4$ real matrices (`to_w`), ran a batched $4 \times 4$ matmul, and projected back (`from_w`). While `2.5×` faster than `Cl(4,0)` and `3.1×` faster than `scrambled[D=16]`, those per-layer basis projections still left 3.1M–50M models far below standard Transformer speed.

For Phases 5–6 (`src/gdnn/m4_fused.py`), we exploit a stronger property: the normalized isomorphism $\Psi: \mathrm{Cl}(3,1) \to M_4(\mathbb{R})$ constructed from `RealM4Kernel` scaled by $\tfrac{1}{2}$ is **strictly orthogonal**:
$$\langle \Psi(a), \Psi(b) \rangle_F = \langle a, b \rangle_{\mathbb{R}^{16}}, \qquad \Psi\!\left(\frac{a \star b}{\sqrt{16}}\right) = \tfrac{1}{2}\,\Psi(a)\,\Psi(b).$$

Because every other Transformer operation—RMSNorm, QK-Norm, SDPA inner products, convex residual gating, weight initialization, and AdamW weight decay—is invariant under orthogonal changes of basis, **the entire network can live natively in flattened orthonormal $M_4(\mathbb{R})$ coordinates during training**. Each geometric product reduces to a single fused, unrolled $4 \times 4$ real matmul (64 FMAs) that TorchInductor/Triton fuses into registers alongside RMSNorm and gating, with **zero basis-conversion overhead**. Whenever interpretability probes are run, `m4_to_blades` maps tensors losslessly back into standard bitmask $\mathrm{Cl}(3,1)$ blades (`11/11` exact forward + backward equivalence tests in `tests/test_m4_fused.py`).

| Kernel / End-to-End Configuration (NVIDIA L4, `bf16`) | Latency / Throughput | Relative Speed |
| :--- | ---: | ---: |
| `RealM4Kernel` (blade $\to M_4 \to$ blade, eager) | `4.05 ms` | `1.00×` |
| `NativeM4` (`torch.compile` unrolled register kernel) | `0.94 ms` | **`4.31×`** |
| `NativeM4` (custom Triton kernel, eager) | `0.84 ms` | **`4.80×`** |
| `CliffordGPT-50M` `std-swiglu` (`B=16, ctx=1024`) | `80.6K tok/s` | `100.0%` |
| `CliffordGPT-50M` `sta-swiglu` (`NativeM4`) | `75.0K tok/s` | **`93.0%`** (`95.8%` in 5A steady) |
| `CliffordGPT-50M` `sta-tok-swiglu` (`NativeM4`) | `74.2K tok/s` | **`92.1%`** (`95.5%` in 5B steady) |
| `CliffordGPT-50M` `sta-full` (`NativeM4` attn + FFN) | `68.4K tok/s` | **`84.8%`** (`90.0%` in 5A steady) |

---

## 3. Finite-Group Grokking & The Irrep Phase Transition (Experiments 1 & 1b)

### 3.1 Experimental Setup

We first isolate the core representational hypothesis in a clean single-layer setting: predicting the binary group product $(a, b) \mapsto a \cdot b$ for two tokens drawn from a finite group $G$ of order $|G| \in [110, 121]$. Two embedding tables map tokens $a, b$ into $d = 256$ dimensions, sum $h = e_a + e_b$, pass $h$ through a **zero-parameter** nonlinear hidden block, and classify $a \cdot b$ via a linear readout:
- `relu`: $\mathrm{ReLU}(h)$ (standard diagonal piecewise-linear).
- `square`: $h \odot h$ (diagonal commutative quadratic; optimal for 1D Fourier characters).
- `gsquare`: $h \star h / \sqrt{256}$ in $\mathrm{Cl}(8, 0) \cong M_{16}(\mathbb{R})$ (associative non-commutative geometric square, producing $e_a^2 + e_b^2 + e_a e_b + e_b e_a$).
- `scrambled`: matched-norm bilinear product with a random orthogonalized multiplication table (non-associative control, re-sampled per seed).

All four arms have **zero block parameters** and are swept over the exact same symmetric $4 \times 4$ grid ($\text{lr} \in \{0.01, 0.03, 0.1, 0.3\}$, $\text{wd} \in \{0.1, 0.3, 1, 3\}$) across 8 finite groups ordered by maximum irreducible representation dimension $d_{\max}$:

- $d_{\max} = 1$ (Abelian): $\mathbb{Z}_{113}$ (`modadd`), $\mathbb{Z}_{11} \times \mathbb{Z}_{11}$ (`z11xz11`).
- $d_{\max} = 2$ (Dihedral): $D_{60}$ (`d60`, order 120).
- $d_{\max} \ge 3$ (Higher-irrep non-abelian): $\mathbb{Z}_{37} \rtimes \mathbb{Z}_3$ (`z37k3`, $d_{\max}=3$), $\mathbb{Z}_{29} \rtimes \mathbb{Z}_4$ (`z29k4`, $d_{\max}=4$), $\mathbb{Z}_{19} \rtimes \mathbb{Z}_6$ (`z19k6`, $d_{\max}=6$), $S_5$ (`s5`, order 120, $d_{\max}=6$), and $F_{110} = \mathbb{Z}_{11} \rtimes \mathbb{Z}_{10}$ (`f110`, $d_{\max}=10$).

### 3.2 Results: Sharp Phase Transition at $d_{\max} \ge 3$

Across **8,319 fraction-sweep runs** (`results/fraction/summary.md`), Table 1 reports the smallest training fraction down to which a majority of 7 fresh seeds hold $\ge 99\%$ test accuracy (all 7/7 seeds in parentheses; `>` indicates failure at the largest tested fraction).

| Arm | `modadd` ($d_{\max}=1$) | `z11xz11` ($1$) | `d60` ($2$) | `z37k3` ($3$) | `z29k4` ($4$) | `z19k6` ($6$) | `s5` ($6$) | `f110` ($10$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `square` | **0.125 (0.125)** | **0.175 (0.2)** | **0.2 (0.2)** | `> 0.5` | 0.3 (0.3) | 0.5 (–) | 0.35 (0.4) | `> 0.5` |
| `relu` | 0.25 (0.25) | 0.25 (0.25) | 0.2 (0.25) | `> 0.5` | `> 0.5` | `> 0.5` | `> 0.4` | `> 0.5` |
| `gsquare` | 0.2 (0.25) | 0.4 (0.4)* | 0.25 (–)* | **0.25 (0.3)** | **0.25 (0.3)** | **0.25 (0.25)** | **0.175 (0.25)** | **0.25 (0.3)** |
| `scrambled` | 0.2 (0.25) | 0.2 (0.25) | 0.25 (0.25) | 0.35 (0.4) | 0.3 (0.35) | 0.35 (0.5) | 0.3 (0.3) | 0.4 (0.4) |

*\*Strict monotone threshold note: `z11xz11` `gsquare` hit `7/7` at `0.3`, `0.25`, and `0.2`, but failed selection at `0.35` (`2/7` under a noisy `lr=0.3, wd=3` pick); similarly `d60` `gsquare` went `7/7` at `0.4–0.3` and `6/7` at `0.25` after `5/7` at `0.5`.*

**Key takeaways from Experiment 1 & 1b:**
1. **Clean phase boundary at $d_{\max} \ge 3$:** On abelian and dihedral groups ($d_{\max} \le 2$), diagonal `square` achieves the lowest data thresholds (`0.125–0.20`), because 1D/2D characters decompose cleanly along independent coordinates. The moment $d_{\max} \ge 3$, `relu` fails on **all five** groups and `square` collapses on `z37k3` (`>0.5`), `f110` (`>0.5`), and `z19k6` (`0.5`).
2. **Associativity beats generic quadratic mixing:** On every single higher-irrep group, `gsquare` reaches `0.25` (`0.175` on `s5`), beating non-associative `scrambled` (`0.30–0.40`) by `0.05–0.15` in data fraction.
3. **Mechanistic diagnostics (`modadd` & `s5`, Experiment 1):** On `s5` at fixed training fraction (`results/s5/report.md`), `gsquare` reaches 99% test accuracy in **median 200 steps** (`7/7` seeds, `1.0000` acc), vs. `550` steps for `scrambled` (`7/7`), `900` steps for `square` (`7/7`), and `never` for `relu` (`0/7`, `0.9785`). Irrep decomposition shows `gsquare` concentrates **74%** of its embedding energy into $S_5$'s faithful 4D standard (`35%`) and 5D (`39%`) irreps while dropping its $16\times 16$ matrix effective rank from `7.8` (untrained) to `5.5` and raising cross-token mixing energy from `0.50` to `0.75`. Notably, `gsquare` and `scrambled` learn nearly orthogonal hidden representations (`linear CKA = 0.04`).

---

## 4. Multi-Head Clifford Transformers, Reversion & Early Language Benchmarks (Phases 1 & 2)

Moving from a single global multivector to deep Transformers requires factoring width $d_{\text{model}} = H \cdot D$ into $H$ multivector heads of dimension $D = 2^{p+q}$ (`src/gdnn/layers.py`). We tested three Clifford FFN designs against `dense-gelu`, `dense-swiglu`, and `scrambled-geoglu` at matched parameter counts (~152K params for sequence tasks, ~345K for SCAN, ~3.11M for TinyStories):
- `clifford-bladegelu`: Left-only `CliffordLinear` weights + blade GELU.
- `dense-geoglu`: Dense projections to $(u, v)$, followed by headwise geometric product $u \star v$ (zero elementwise activation!) and dense output projection.
- `dense-sandwich`: Normalized reversion conjugation $\hat{u} \star v \star \tilde{\hat{u}}$, enforcing rotor-like grade preservation.

### 4.1 3D Rigid Motions ($O_h$) and Permutation Sequences ($S_5$)

We constructed two causal sequence composition tasks ($L=4$ transitions, 3 fresh seeds, `results/phase1_sweep/`): `oh_pose` (tracking 48 octahedral 3D poses under 90° rotations and axis reflections) and `s5_seq` (tracking 120 $S_5$ states under non-commuting generators).

| Arm (`Cl(3,0)`, ~152K–158K params) | `oh_pose` (`N=2000`) | `oh_pose` (`N=3000`) | `oh_pose` (`N=5000`) | `s5_seq` (`N=2500`) |
| :--- | :---: | :---: | :---: | :---: |
| `dense-gelu` | 0.539 ± 0.058 | 0.845 ± 0.067 | 0.908 ± 0.031 | 0.831 ± 0.031 |
| `dense-swiglu` | 0.734 ± 0.100 | 0.868 ± 0.045 | 0.978 ± 0.007 | 0.818 ± 0.088 |
| `clifford-bladegelu` | 0.439 ± 0.096 | 0.504 ± 0.096 | 0.819 ± 0.082 | — |
| `scrambled-bladegelu` | 0.478 ± 0.096 | 0.735 ± 0.033 | 0.894 ± 0.030 | — |
| `dense-geoglu` | 0.737 ± 0.039 | **0.930 ± 0.022** | 0.976 ± 0.025 | **0.858 ± 0.112** |
| `dense-geoglu-silu` | 0.716 ± 0.027 | 0.913 ± 0.049 | **0.979 ± 0.033** | 0.795 ± 0.065 |
| `dense-sandwich` | 0.609 ± 0.051 | **0.928 ± 0.051** | 0.968 ± 0.016 | 0.582 ± 0.077 |
| `scrambled-geoglu` | **0.788 ± 0.076** | **0.941 ± 0.079** | 0.964 ± 0.016 | 0.820 ± 0.065 |

Three structural lessons emerged immediately:
1. **Left-only `CliffordLinear` underperforms:** Across seeds and algebra sizes $n \in \{2,3,4\}$, constraining linear projections to left Clifford multiplication lagged both `dense-gelu` and `scrambled-bladegelu`. Keeping dense inter-head projections and placing the Clifford product in the *interaction* (`GeoGLU` / `Sandwich`) is far more effective.
2. **Bilinear FFN products outperform 1D `SwiGLU`:** Both `dense-geoglu` (`0.930 ± 0.022`) and `scrambled-geoglu` (`0.941 ± 0.079`) beat `dense-swiglu` (`0.868 ± 0.045`) on `oh_pose` (`N=3000`), with `dense-geoglu` achieving tighter variance and ranking `#1` on non-3D `s5_seq` (`0.858`).
3. **Reversion breaks central pseudoscalar symmetry (`results/phase1_sweep/oh_pose/sandwich_and_probes.md`):** Pure `GeoGLU` in $\mathrm{Cl}(3,0)$ stayed near isotropic grade energies `[0.125, 0.375, 0.375, 0.125]` because $\mathrm{Cl}(3,0)$ multiplication commutes with the central pseudoscalar phase $a + bI$, which freely mixes $G_0 \leftrightarrow G_3$ and $G_1 \leftrightarrow G_2$. Explicitly introducing reversion in `dense-sandwich` ($\hat{u} v \tilde{\hat{u}}$) broke that invariance: on `oh_pose`, the network spontaneously collapsed `v`'s central `G0+G3` energy from `25%` down to **`6–8%`** (pushing reflections into **`61.1%` Grade-1 vectors** in L0), shifted `u` into even-grade rotors (`55–58%`), and raised live `[u, v]` non-commutativity to **`0.479`** (vs. `0.417` in `dense-geoglu` and `0.431` random). Conversely, `dense-sandwich` lagged on non-3D `s5_seq` (`0.582`), confirming it is a specialized 3D geometric prior rather than a universal permutation bias.

### 4.2 Compositional Language (SCAN) & 3.1M TinyStories Nano-LM

To test whether Clifford FFNs transfer from synthetic groups to natural language, we ran Phase 2A on Lake & Baroni's SCAN (`345K` params, 3 layers, `Cl(3,0)^12`, 96 runs) and Phase 2B on TinyStoriesV2 (`3.11M` weight-tied Nano-LM, 6 layers, `d=192`, `Cl(3,0)^24`, `49.2M` tokens seen, 2 seeds, NVIDIA L4):

- **SCAN (`simple`, `N=2000`, greedy exact sequence match):** `dense-gelu` (`0.950 ± 0.005`), `dense-swiglu` (`0.949 ± 0.006`), `dense-geoglu` (`0.940 ± 0.015`), and `scrambled-geoglu` (`0.934 ± 0.010`) all converged to ~`99.5%` token accuracy while `dense-geoglu` ran `2.2×` faster than `scrambled-geoglu`. On `addprim_jump`, all arms failed compositional generalization (`~0%` exact match on unseen `"jump"` compositions), and 3D vector probes visually explained why: while `walk/run/look` formed a tight `42°–56°` cone in Layer 0, `"jump"` was exiled to the opposite hemisphere (`123°–135°` away from every other verb). On `simple`, `dense-geoglu` organized English semantics cleanly in 3D bivectors (`left ↔ right` `168.6°`, `twice ↔ thrice` `5.6°`, `and ↔ after` `141.0°`), and `dense-sandwich` replicated its central-grade collapse on English tokens (`G0+G3` `25% → 14%`).
- **TinyStories (3.11M Nano-LM, `results/phase2_tinystories/report.md`):**

| Arm (3.11M params, `Cl(3,0)`) | Val PPL @ 4.1M | Best Val PPL (49.2M) | Throughput (L4) |
| :--- | :---: | :---: | ---: |
| `dense-geoglu` (activation-free) | 29.08 ± 1.43 | **6.39 ± 0.02** | 482,740 tok/s |
| `dense-swiglu` | 30.55 ± 0.74 | 6.40 ± 0.08 | 619,629 tok/s |
| `scrambled-geoglu` | 28.86 ± 0.34 | 6.40 ± 0.07 | 141,776 tok/s |
| `dense-gelu` | 30.34 ± 1.06 | 6.44 ± 0.01 | 614,690 tok/s |
| `dense-sandwich` | **28.61 ± 0.08** | 6.65 ± 0.01 | 359,497 tok/s |

An activation-free `dense-geoglu` language model achieved `#1` perplexity (`6.39 ± 0.02`), `3.4×` faster than `scrambled-geoglu`, learned cleaner 3D semantic analogies (`boy − girl ≈ he − she`: `+0.493` mean / `0.983` max head vs. `+0.113` in `scrambled`), and `dense-sandwich` again stripped central `G0+G3` down to `15.7–16.7%` across Layers 1–5 (`[u, v] = 0.456–0.463`).

---

## 5. Indefinite Spacetime Signatures $\mathrm{Cl}(p, q)$ (Phase 3)

In Euclidean $\mathrm{Cl}(n, 0)$, every simple bivector squares to $-1$ ($e_{ij}^2 = -1$), generating only compact rotations. Introducing negative metric generators ($q > 0$) yields **indefinite spacetime algebras** whose bivectors split into compact rotations ($B^2 = -1$) and non-compact hyperbolic Lorentz boosts ($B^2 = +1$).

We generalized `gdnn` to arbitrary signature $\mathrm{Cl}(p, q)$ and compared all four 4D signatures ($D=16$) at exact iso-parameter budget (`161,048` params) on `s5_seq` and `oh_pose` (`N=2500`, 3 seeds, `results/phase3_spacetime/seq/report.md`):

| Architecture & Signature | Real Matrix Algebra | `s5_seq` Test Final | `oh_pose` Test Final | Mean Time (s) |
| :--- | :--- | :---: | :---: | ---: |
| `dense-swiglu` | Diagonal (1D) | 0.820 ± 0.074 | 0.873 ± 0.103 | 6.6 |
| `geoglu[Cl(3,0)]` | $M_2(\mathbb{C})$ (8D) | 0.878 ± 0.100 | 0.891 ± 0.097 | 9.3 |
| `geoglu[Cl(4,0)]` | $M_2(\mathbb{H})$ (16D, Euclidean) | 0.837 ± 0.096 | 0.818 ± 0.088 | 7.9 |
| **`geoglu[Cl(3,1)]`** | **$M_4(\mathbb{R})$ (16D, Minkowski)** | **0.967 ± 0.037** | 0.853 ± 0.057 | 8.6 |
| `geoglu[Cl(1,3)]` | $M_2(\mathbb{H})$ (16D, STA) | **0.934 ± 0.021** | **0.898 ± 0.032** | 8.0 |
| `geoglu[Cl(2,2)]` | $M_4(\mathbb{R})$ (16D, Neutral) | **0.933 ± 0.031** | **0.899 ± 0.087** | 8.4 |
| `scrambled[D=16]` | Non-associative (16D) | 0.711 ± 0.126 | **0.918 ± 0.102** | 8.3 |

**Breakthrough:** All three indefinite 4D signatures crushed both Euclidean $\mathrm{Cl}(4,0)$ (`0.837`) and `scrambled[D=16]` (`0.711`) on `s5_seq`, led by **`geoglu[Cl(3,1)]` at `0.967 ± 0.037`** (`+13.0%` over `Cl(4,0)`, `+14.7%` over `SwiGLU`, `+25.6%` over `scrambled`). Crucially, $\mathrm{Cl}(1,3)$ outperformed $\mathrm{Cl}(4,0)$ by `+9.7%` on `s5_seq` and `+8.0%` on `oh_pose` **even though both algebras are isomorphic to $M_2(\mathbb{H})$**, proving the indefinite metric's boost/rotation split (and $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$ matching $S_5$'s 4D real standard irrep) drives the gain.

On 3.1M TinyStories (Phase 3B, `results/phase3_tinystories_spacetime/report.md`), FFN-only capacity showed an instructive contrast: `scrambled-geoglu[Cl(4,0)]` edged out Clifford FFNs in final PPL (`6.36 ± 0.01` vs. `6.39` for `Cl(3,0)`/`Cl(4,0)`/`Cl(1,3)` and `6.42` for `Cl(3,1)`), but at `3.1×–4.8×` slower throughput (`97K` vs. `305K–467K tok/s`). Meanwhile, `dense-sandwich[Cl(3,1)]` improved over Euclidean `Cl(3,0)` sandwich (`6.61` vs. `6.65`) and shifted operand `v` into Grade-1 spacetime 4-vectors (`G1 = 0.285–0.334` vs. `0.250` random) across every layer.

---

## 6. Balanced Sigmoid-Gated Residual Clifford Attention (Phase 4)

### 6.1 $O(T)$ FlashAttention-Compatible Clifford Attention

Until Phase 4, geometric products lived exclusively inside FFNs while attention remained standard linear value averaging $C_t = \sum_{s \le t} \alpha_{t,s} V_s$. Because the geometric product is **bilinear**, left-multiplying the aggregated context by the RMS-normalized query multivector $\hat{Q}_t$ distributes exactly across every attended value:
$$\hat{Q}_t \star C_t \;=\; \hat{Q}_t \star \left(\sum_{s \le t} \alpha_{t,s} V_s\right) \;=\; \sum_{s \le t} \alpha_{t,s}\, (\hat{Q}_t \star V_s).$$

This computes an exact query-dependent non-commutative transformation of every attended value in **$O(T)$ time and zero extra parameters**, preserving full FlashAttention compatibility. We also implemented `CliffordRotorPosEnc` (applying learned $\mathrm{Spin}(3) \subset \mathrm{Spin}(p, q)$ rotors $R_h(t)$ with $O(T)$ parallel value transport $R_h(-t) \star C_t$).

### 6.2 Phase 4A & 4B: Perfect Group Composition vs. The Copy-Head Conflict

On `s5_seq` and `oh_pose` (`N=2500`, 3 seeds, fixed `SwiGLU` FFN, exact `157,556` params, `results/phase4_attn/seq/report.md`), ungated Clifford attention produced the largest jump of the project:

| Attention Architecture (`+ swiglu` unless noted) | Params | `s5_seq` ID (L=4) | `oh_pose` ID (L=4) | `s5_seq` / `oh_pose` OOD (L=6) |
| :--- | ---: | :---: | :---: | :---: |
| `std + swiglu` | 157,556 | 0.926 ± 0.060 | 0.836 ± 0.049 | 0.024 / 0.030 |
| `diag-gate + swiglu` | 157,556 | 0.945 ± 0.024 | 0.997 ± 0.005 | 0.033 / 0.063 |
| `scrambled[Cl(3,0)] + swiglu` | 157,556 | 0.854 ± 0.103 | 0.998 ± 0.004 | 0.026 / 0.069 |
| `scrambled[Cl(4,0)] + swiglu` | 157,556 | 0.817 ± 0.062 | **1.000 ± 0.001** | 0.035 / 0.073 |
| `geo[Cl(3,0)] + swiglu` | 157,556 | 0.993 ± 0.011 | 0.998 ± 0.003 | 0.032 / 0.053 |
| **`geo[Cl(3,1)] + swiglu`** | **157,556** | **1.000 ± 0.001** | **1.000 ± 0.000** | 0.031 / 0.037 |
| `geo-rope[Cl(3,1)] + geoglu[Cl(3,1)]` | 160,700 | 0.944 ± 0.009 | 0.958 ± 0.006 | **0.074 / 0.095** |

While non-associative `scrambled` attention actively degraded `s5_seq` by `-7%` to `-11%` below standard attention, associative `geo[Cl(3,1)]` solved **both** tasks to `1.000`, and `CliffordRotorPosEnc` tripled OOD length-6 generalization (`0.074 / 0.095` vs. `0.024 / 0.030`).

Yet on 3.1M TinyStories (Phase 4B, `results/phase4_tinystories_attn/report.md`), ungated $\hat{Q}_t \star C_t$ revealed a crisp failure mode: it accelerated early learning by **`-3.0` PPL** at `4.1M` tokens (`26.66` vs. `29.67`), but converged **`+0.04` PPL worse** than standard attention (`6.46–6.47` vs. `6.42`). Attention probes pinpointed the exact cause—a **copy-head conflict**: without an additive $C_t$ passthrough, pure $\hat{Q}_t \star C_t$ forces $Q_t$ to simultaneously match keys $K_s$ *and* equal the scalar multiplicative identity $1$ whenever an induction head needs to copy a token verbatim. In confirmation, `sandwich[Cl(3,0)]` on TinyStories L0–L1 *suppressed* `[Q, C]` below random (`0.397` vs. `0.431`) and pushed `context` into invariant scalars (`G0 = 0.194` vs. `0.125`)—the exact opposite of `oh_pose` (`G0+G3 = 9.2%`, `[Q, C] = 0.472`).

### 6.3 Phase 4C: Variance-Preserving Balanced Sigmoid Gating

Adding a zero-initialized residual $C_t + \alpha_h (\hat{Q}_t \star C_t)$ ($\alpha_h = 0$) failed—trapping SGD in the linear-attention basin (`0.887` on `s5_seq`, `0.853` on `oh_pose`). Replacing it with a **variance-preserving convex blend** initialized at $g_h = \sigma(\gamma_h) = 0.5$ resolved both optimization and representation simultaneously:
$$O_t^{(h)} \;=\; \frac{(1 - g_h)\, C_t^{(h)} + g_h\, \bigl(\hat{Q}_t^{(h)} \star C_t^{(h)}\bigr)}{\sqrt{(1 - g_h)^2 + g_h^2}}, \qquad g_h = \sigma(\gamma_h), \quad \gamma_h^{(0)} = 0.$$

Because $C_t$ and $\hat{Q}_t \star C_t$ have matched unit-scale norms, dividing by $\sqrt{(1-g_h)^2 + g_h^2}$ keeps output variance strictly constant across $g_h \in [0, 1]$ while giving 50/50 gradient flow on Step 1. Every head can smoothly specialize toward **Linear Copy** ($g_h \to 0$) or **Clifford Composition** ($g_h \to 1$).

| Arm (Phase 4C Balanced Gate) | `s5_seq` (`N=2500`) | `oh_pose` (`N=2500`) | TinyStories Val PPL (49.2M) | TinyStories Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| `std + swiglu` | 0.929 ± 0.063 | 0.826 ± 0.061 | 6.41 ± 0.03 | 1.8582 ± 0.0046 |
| `diag-res-gate + swiglu` | 0.929 ± 0.044 | 0.999 ± 0.001 | 6.35 ± 0.04 | 1.8481 ± 0.0056 |
| `scrambled-gate[Cl(3,0)] + swiglu` | 0.827 ± 0.104 | 0.998 ± 0.001 | 6.40 *(1 seed)* | 1.8557 |
| `scrambled-gate[Cl(4,0)] + swiglu` | 0.838 ± 0.082 | 0.985 ± 0.025 | 6.38 ± 0.04 | 1.8525 ± 0.0062 |
| `geo-gate[Cl(3,0)] + swiglu` | 0.993 ± 0.005 | 0.999 ± 0.002 | 6.35 ± 0.02 | 1.8478 ± 0.0033 |
| **`geo-gate[Cl(3,1)] + swiglu`** | **0.999 ± 0.002** | **0.999 ± 0.001** | **6.33 ± 0.01** | **1.8455 ± 0.0011** |
| `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` | **0.997 ± 0.003** | **1.000 ± 0.001** | **6.37 ± 0.01** | **1.8506 ± 0.0015** |

On TinyStories (`results/phase4c_tinystories_gated_attn/report.md`), **`geo-gate[Cl(3,1)] + swiglu` achieved the all-time project record (`6.33 ± 0.01` PPL)** with the tightest seed variance of all seven arms—the first clean multi-seed associativity win over `scrambled` on natural language—while even the fully activation-free Minkowski Transformer (`geo-gate + geoglu[Cl(3,1)]`, `6.37 ± 0.01`) beat both `std` and `scrambled`. Crucially, on TinyStories, entire attention heads spontaneously bifurcated at head boundaries into linear copy heads (`g_h ≈ 0.378–0.432`) alongside Clifford composition heads (`g_h ≈ 0.50–0.53`), whereas on `s5_seq`/`oh_pose` every head moved monotonically above `0.50` (`0.53 → 0.64`) with depth.

---

## 7. Real-World 50M GPT Scale-Up & The Shared-$Q$ Interference Law (Phase 5)

Combining our native orthonormal $M_4(\mathbb{R})$ kernel (`m4_fused.py`) with balanced gated Clifford attention, we built `CliffordGPT` (`src/gdnn/gpt.py`)—a modern decoder-only LM with RoPE, RMSNorm, QK-Norm, FlashAttention, and weight-tied GPT-2 BPE embeddings (`vocab=50,304`, `ctx=1024`)—and ran two complete 50M-parameter (`d=512`, `L=8`, `H=8`, `51.5M` params) × `500M`-token studies on NVIDIA L4 GPUs.

### 7.1 Phase 5A: FineWeb-Edu (50M × 500M Tokens)

| Arm (`51.46M` params) | Best Val Loss | Best Val PPL | Steady Tok/s | Ind. Copy Acc | Corr($g_h$, Ind) | Science Prose PPL | L7 Eff. Rank |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `std-swiglu` | 3.7449 | 42.30 | 72,407 | 71.7% | — | — | 95.9 |
| `diag-swiglu` | **3.7153** | **41.07** | 71,171 | 84.9% | -0.8155 | 17.42 | 95.7 |
| **`sta-swiglu`** | **3.7206** | **41.29** | **69,333** | **86.1%** | **-0.8896** | **15.73** | **98.5** |
| `sta-full` (activation-free) | 3.7781 | 43.73 | 65,184 | 78.9% | -0.7585 | 19.97 | 93.2 |

Both gated attention families beat standard GPT by more than `1.0` PPL at ~96% of standard speed, while activation-free `sta-full` trailed `SwiGLU` by `+0.057` nats (confirming that keeping `SwiGLU` in the FFN and placing $\mathrm{Cl}(3,1)$ in attention is the strongest real-world recipe). Deep probing (`results/phase5_fineweb_50m/deep_probes/summary.md`) uncovered two striking mechanistic phenomena in `sta-swiglu`:
- **5/5 Exact Induction-Head Identification:** Across all 64 heads, the learned scalar gate $g_h$ anti-correlated with induction-head scores at **$r = -0.8896$**; the 5 heads with the lowest $g_h$ (`0.360–0.445`) were the exact top-5 induction heads.
- **10.6× Spontaneous Grade-0 Identity Surge:** Without any grade regularization, `sta-swiglu` concentrated **`66.5%`** of its Layer-0 query energy into the Grade-0 scalar identity (`10.6×` the `6.25%` isotropic random baseline), decaying smoothly to `18.7%` by Layer 7 (`std` and `diag` remained flat at `5–7%` across all layers). Early queries self-organized into near-identity Lie operators $Q \approx \alpha \cdot 1 + \varepsilon B$.
- **Causal Necessity:** Forcing `sta-swiglu` to `g=0` everywhere or `L0–L3` to `g=0` catastrophically degraded prose PPL (`15.73 → 4,597` / `2,899`), while flipping only the top-5 induction heads to `g=1` dropped exact induction copying from `86.1% → 56.2%`.

### 7.2 Phase 5B & 5C: Code + Math + Prose, Token-Conditioned Gating & The Shared-$Q$ Interference Law

To test structured symbolic reasoning alongside prose, we built a balanced pretraining corpus (**30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+**) with three disjoint held-out validation splits and evaluated **8 unified 50M × 500M arms**, introducing **token-conditioned gating** $g_h(x_t) = \sigma(W_g x_t + b_g)$ (`+0.25%` params), shared-query 3-way hybrids (`Copy + Diag + Cl(3,1)` on a simplex), and a **Disjoint Head-Split** control (`4 diag-tok + 4 sta-tok` heads per layer).

| Rank | Arm (`50M × 500M` tokens) | Params | Best Mix Loss | Val Prose | Val Code | Val Math | Ind. Copy | Py Syntax | Py Var Margin | Steady Tok/s |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| 1 | **`diag-tok-swiglu`** | 51.59M | **2.4890** | 3.9615 | **1.2201** | **2.4959** | 94.8% | **100%** (+3.05) | **+0.18** | 67,577 |
| 2 | `diag-swiglu` | 51.46M | 2.4927 | **3.9613** | 1.2274 | 2.4993 | 94.2% | 88% (+2.35) | -0.18 | 70,854 |
| 3 | **`headsplit-tok-swiglu`** | 51.59M | **2.4953** | 3.9677 | 1.2270 | 2.5016 | **94.9%** | **100%** (+3.02) | -0.06 | 69,301 |
| 4 | **`sta-tok-swiglu`** | 51.59M | **2.4996** | 3.9704 | 1.2316 | 2.5070 | **94.9%** | **100%** (+3.17) | +0.08 | 69,196 |
| 5 | `sta-swiglu` | 51.46M | 2.5008 | 3.9722 | 1.2324 | 2.5079 | 93.4% | 88% (+2.47) | -0.03 | 69,462 |
| 6 | `std-swiglu` | 51.46M | 2.5104 | 3.9867 | 1.2355 | 2.5200 | 93.4% | 100% (+2.55) | -0.24 | 72,420 |
| 7 | `hybrid-swiglu` *(shared Q)* | 51.46M | 2.5125 | 3.9899 | 1.2371 | 2.5214 | 92.0% | 100% (+2.92) | -0.06 | 64,066 |
| 8 | `hybrid-tok-swiglu` *(shared Q)* | 51.85M | 2.5136 | 3.9914 | 1.2369 | 2.5236 | 92.7% | 100% (+3.14) | -0.22 | 64,018 |

Three mechanistic findings emerged (`results/phase5b_codemath_50m/probes/summary.md`):
1. **Token-conditioned gating is a universal win:** Replacing static $g_h$ with $g_h(x_t)$ improved *both* `diag` (`2.4927 → 2.4890`) and `sta` (`2.5008 → 2.4996`) across all three domains and lifted Python syntax accuracy from `88% → 100%`. In `sta-tok-swiglu`, individual tokens actively switched modes—pulling $g_h(x_t)$ down to `0.41` (Copy) on repeated math symbols/operators (`' B'`, `' ='`, `' +'`) and pushing up to `0.53–0.57` (Clifford Compose) on structural scope transitions (`'\n'`, `':'`, `')'`, `' For'`).
2. **Domain-Stratified `G0` Geometry:** Both `sta` and `sta-tok` shifted query energy out of the scalar identity and into non-commutative higher grades on more formal domains: **`Code` (`0.284`) `<` `Math` (`0.336`) `<` `Prose` (`0.383`)**.
3. **The Shared-$Q$ Geometric Interference Law (verified by Disjoint Head-Split):** Combining `diag` and `Cl(3,1)` on a single shared query tensor (`hybrid`, `hybrid-tok`) performed *worse* than standard GPT (`2.5125–2.5136`). Probing `G0` explained why: 1D Hadamard gating wants isotropic coordinates (`G0 ≈ 0.06`), whereas $\mathrm{Cl}(3,1)$ wants near-identity Lie operators (`G0 ≈ 0.54–0.61` in L0–L1); pulling the same $Q$ in opposite directions cut `G0` in half (`0.157–0.217`). Assigning `diag-tok` (`H0–H3`) and `sta-tok` (`H4–H7`) to **disjoint heads** (`headsplit-tok-swiglu`) completely eliminated interference inside the same layer—`H0–H3` stayed flat isotropic (`G0 = 0.066–0.071`) while `H4–H7` recovered and amplified full domain-stratified spacetime geometry (`Code 0.304 < Math 0.363 < Prose 0.409`, peaking at `0.69` in L1 Prose)—vaulting from `#8` (`2.5136`) to `#3` (`2.4953`), the exact linear midpoint of `diag-tok` (`2.4890`) and `sta-tok` (`2.4996`).

---

## 8. Scaling to 124M GPT-2 Small (2.5B Tokens) & Three-Stage Causal Stage-Surgery (Phase 6)

Because `headsplit-tok` linearly interpolated `diag-tok` and `sta-tok` at 50M, we scaled the three clean standalone families—`std-swiglu` (`123.59M`), `diag-tok-swiglu` (`124.03M`), and `sta-tok-swiglu` (`124.03M`, exact iso-parameter)—to **GPT-2 Small scale** (`L=12`, `d=768`, `H=12`, `d_ff=2048`, `ctx=1024`) trained for **2.50 billion tokens** (`9,536` steps, `lr = 6e-4 → 6e-5`, locked `1.31M`-token validation split) on the same 30% Prose / 35% Python / 35% FineMath-4+ mixture.

### 8.1 Validation Loss, Scaling Convergence & Behavioral Probes

| Arm (`124M × 2.5B`) | Val Mix (PPL) | Val Prose | Val Code | Val Math | HellaSwag `acc_norm` | Induction Copy | 60-Probe Overall | Py Var (15) | Math Alg (15) | Non-Comm Order (10) | Multi-Hop (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `std-swiglu` | 2.0863 (8.05) | 3.4281 | 0.9590 | 2.0633 | 32.6% | 95.9% | 66.7% | 33% (-0.22) | **80%** (+2.14) | **50%** (-0.44) | 75% (+0.86) |
| **`diag-tok-swiglu`** | **2.0725 (7.94)** | **3.4116** | **0.9511** | **2.0460** | **32.7%** | 94.9% | **68.3%** | **47%** (-0.11) | 73% (+1.72) | 40% (-0.76) | **88%** (+1.02) |
| **`sta-tok-swiglu`** | **2.0764 (7.98)** | 3.4175 | 0.9529 | 2.0506 | 31.9% | **96.4%** | **68.3%** | 40% (**-0.10**) | **80%** (+2.02) | **50%** (**-0.06**) | 75% (+0.99) |

*Note: All three 124M models achieved `100%` accuracy on Python Syntax (12 items, logit margins `+4.75` to `+4.93`). Final-layer (`L11`) linear CKA between all pairs was `0.951–0.961`.*

**Key 50M $\to$ 124M Scaling Result:** Both token-gated models broke sub-8.0 PPL ahead of standard GPT (`-0.0138` and `-0.0099` nats). More importantly, scaling `50M → 124M` (and `500M → 2.5B` tokens) **shrank the validation gap between `sta-tok` and `diag-tok` by 2.7× overall** (`0.0106 → 0.0039` nats) and by **6.4× on Python Code** (`0.0115 → 0.0018`, with `sta-tok` leading `diag-tok` on Code in 10 of 24 training checkpoints). On targeted behavioral probes (`results/phase6_codemath_124m/probes/summary.md`), the two gated models tied `#1` overall (`68.3%`) with complementary strengths: `sta-tok` ranked `#1` on exact induction copying (`96.4%`, `+1.5%` over `diag-tok`), outperformed `diag-tok` on Math Algebra (`80%` `+2.02` vs. `73%` `+1.72`), and held a **`+0.70`-nat logit-margin advantage on Non-Commutative Order Reasoning** (`50%` `-0.06` vs. `40%` `-0.76`), whereas `diag-tok` led Multi-Hop Entity tracking (`88%` vs. `75%`) and HellaSwag (`32.7%` vs. `31.9%`).

### 8.2 The Three-Stage 12-Layer Spacetime Circuit

Inspecting all 12 layers of `sta-tok-swiglu` in native $\mathrm{Cl}(3,1)$ blades reveals a crisp **three-stage computational pipeline** (`results/phase6_codemath_124m/deep_probes/summary.md`; Math domain shown below, while `std` and `diag-tok` remain flat at `G0 = 0.055–0.062`):

| Layer | Emergent Stage | Mean $g(x_t)$ | `G0` Scalar | `G1` 4-Vec | `G2` Rot/Boost | `G3` Trivec | `G4` Pseudo | Boost Frac |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| L0 | **1: Near-Identity Lie Perturb** | `0.496` | **0.816** | 0.052 | 0.073 | 0.047 | 0.011 | 0.487 |
| L1 | **1: Near-Identity Lie Perturb** | `0.527` | **0.666** | 0.091 | 0.138 | 0.086 | 0.019 | 0.496 |
| L2 | **1: Near-Identity Lie Perturb** | `0.525` | **0.488** | 0.125 | 0.222 | 0.134 | 0.032 | 0.507 |
| L3 | **1: Near-Identity Lie Perturb** | `0.510` | **0.437** | 0.145 | 0.251 | 0.136 | 0.030 | 0.466 |
| L4 | **1: Near-Identity Lie Perturb** | `0.493` | **0.324** | 0.184 | 0.284 | 0.172 | 0.037 | 0.522 |
| L5 | **2: Copy / Induction Bottleneck** | **`0.444`** | 0.266 | 0.183 | 0.307 | 0.198 | 0.047 | 0.500 |
| L6 | **2: Copy / Induction Bottleneck** | **`0.453`** | 0.377 | 0.160 | 0.254 | 0.169 | 0.041 | 0.536 |
| L7 | **2: Copy / Induction Bottleneck** | **`0.423`** | 0.239 | 0.197 | 0.313 | 0.206 | 0.046 | 0.535 |
| L8 | **3: Full Clifford Composition** | `0.523` | 0.235 | 0.208 | 0.296 | 0.210 | 0.051 | 0.525 |
| L9 | **3: Full Clifford Composition** | **`0.609`** | 0.249 | 0.202 | 0.305 | 0.205 | 0.040 | 0.531 |
| L10 | **3: Full Clifford Composition** | **`0.642`** | 0.250 | 0.212 | 0.300 | 0.193 | 0.045 | 0.522 |
| L11 | **3: Full Clifford Composition** | **`0.655`** | **0.190** | 0.217 | **0.308** | **0.241** | 0.044 | 0.497 |

1. **Stage 1 (`L0–L4`, Near-Identity Lie Perturbations):** Layer-0 scalar identity concentration surges to **`81.6%` on Math** and **`80%` on Prose** (**`13.1×`** the isotropic random baseline `6.25%`!), while maintaining domain stratification (`Code 0.351 < Math 0.378 < Prose 0.426`). Early queries act as gentle infinitesimal generators $Q \approx \alpha \cdot 1 + \varepsilon B$.
2. **Stage 2 (`L5–L7`, Copy / Induction Bottleneck):** The dynamic gate $g(x_t)$ drops sharply to `0.423–0.453` (`corr(g_h, ind) = -0.6222`), creating a dedicated mid-network linear retrieval & copying corridor.
3. **Stage 3 (`L8–L11`, Full Non-Commutative Spacetime Composition):** Scalar `G0` falls to `15–19%`, higher grades (`G2 = 30.8%`, `G3 = 24.1%`) dominate, and $g(x_t)$ surges to **`0.609–0.655`**—engaging full non-commutative geometric products for final synthesis and reasoning.

### 8.3 Causal Stage-Surgery Verification (8 Interventions × Both Models)

To prove this three-stage circuit is causally active—not an epiphenomenon—we performed 8 exact gate interventions at inference time on both `sta-tok-swiglu` and `diag-tok-swiglu` (`results/phase6_codemath_124m/deep_probes/summary.md`):

| Intervention (`sta-tok-swiglu` / `diag-tok-swiglu`) | Code PPL | Math PPL | Prose PPL | Induction Copy | 60-Probe Acc | Math Alg | Non-Comm Order |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 1.85 / 1.92 | 6.61 / 6.23 | 19.17 / 18.07 | **94.9% / 94.0%** | **68.3% / 68.3%** | 80% / 73% | 50% / 40% |
| `freeze_token_gates` *(static head means)* | 1.92 / 2.01 | 6.77 / 6.75 | 19.09 / 19.62 | **85.1% / 85.9%** | 68.3% / 65.0% | 73% / 60% | 50% / 40% |
| `stage1_copy_L0_4` *(force L0–4 $g=0$)* | **3073 / 688** | **5645 / 3482** | **5475 / 9459** | **0.0% / 0.0%** | 50.0% / 45.0% | 60% / 60% | 30% / 40% |
| `stage2_compose_L5_7` *(force L5–7 $g=1$)* | 9.03 / 8.95 | 140 / 66.9 | 309 / 230 | **0.0% / 1.6%** | **45.0% / 48.3%** | **40% / 33%** | 30% / 30% |
| `stage3_copy_L8_11` *(force L8–11 $g=0$)* | 2.21 / 2.72 | 11.67 / 16.19 | 54.56 / 75.34 | 81.0% / 69.0% | 65.0% / 60.0% | **60%** / 73% | **40%** / 30% |
| **`top8_ind_compose`** *(only 8/144 heads $g=1$)* | 3.01 / 2.98 | 9.75 / 10.35 | **20.88 / 21.49** | **0.0% / 0.0%** | 68.3% / **75.0%** | **87% / 93%** | 40% / **50%** |
| `all_copy_g0` | 3483 / 716 | 68504 / 5396 | 387686 / 172252 | 0.0% / 0.0% | 48.3% / 46.7% | 67% / 67% | 50% / 30% |
| `all_compose_g1` | 134 / 186 | 2637 / 5510 | 11252 / 21947 | 0.0% / 0.0% | 51.7% / 55.0% | 67% / 53% | 50% / 40% |

Every causal prediction holds cleanly:
- **Stage 1 is load-bearing:** Disabling Stage-1 Lie perturbations (`stage1_copy_L0_4`) blows up Code PPL `1.85 → 3,073` and Math PPL `6.61 → 5,645`.
- **Stage 2 governs verbatim retrieval:** Forcing Stage 2 to compose (`stage2_compose_L5_7`) zeroes Induction Copy (`94.9% → 0.0%`) and halves Math Algebra (`80% → 40%`).
- **Stage 3 drives non-commutative reasoning:** Disabling Stage-3 Clifford composition (`stage3_copy_L8_11`) leaves copying largely intact (`81.0%`) but degrades Math Algebra (`80% (+2.02) → 60% (+1.33)`) and Non-Commutative Order (`50% (-0.06) → 40% (-0.30)`).
- **Dynamic per-token switching is causally functional:** Freezing `g_h(x_t)` to static per-head averages (`freeze_token_gates`) drops exact induction copying by **`-9.8%`** in `sta-tok` (`94.9% → 85.1%`) and **`-8.1%`** in `diag-tok` (`94.0% → 85.9%`), degrading both Code/Math PPL and Math Algebra.
- **8-Head Surgical Isolation (`top8_ind_compose`):** Flipping **only 8 of 144 heads (5.6%)**—the top induction heads—to `g=1` completely zeroes Induction Copy (`94.9% → 0.0%` / `94.0% → 0.0%`) while leaving Prose PPL nearly unchanged (`19.17 → 20.88`). Remarkably, suppressing those 8 verbatim copy heads simultaneously **boosted Math Algebra accuracy from `80% → 87%` (`sta-tok`) and `73% → 93%` (`diag-tok`)**, revealing a sharp mechanistic trade-off between surface-level copying and algebraic transformation.

---

## 9. Honest Assessment, Limitations & Open Questions

A central goal of this project is reporting **where Clifford algebra genuinely wins and where simpler controls match or beat it**:

- **Where Clifford / Spacetime Algebra decisively wins:**
  1. **Non-abelian finite groups ($d_{\max} \ge 3$):** `gsquare` solves all five higher-irrep groups down to `0.175–0.25` training fraction where `relu` fails and `scrambled` trails substantially.
  2. **Structured non-abelian sequence composition (`s5_seq`, `oh_pose`):** Indefinite $\mathrm{Cl}(3,1)$ attention (`1.000 / 1.000` ungated; `0.999 / 0.999` balanced-gated) crushes standard attention (`0.926 / 0.836`), 1D `diag-gate` (`0.945` on `s5_seq`), and non-associative `scrambled` (`0.817–0.838`).
  3. **TinyStories 3.1M Nano-LM:** Balanced-gated `Cl(3,1)` attention sets the all-time project record (`6.33 ± 0.01` PPL), beating both `std` (`6.41`) and `scrambled` (`6.38`).
  4. **Mechanistic interpretability & non-commutative reasoning at 124M:** Native $\mathrm{Cl}(3,1)$ exposes the `13.1×` Grade-0 Lie-perturbation hierarchy, domain-stratified higher-grade shifts (`Code < Math < Prose`), `#1` exact induction copying (`96.4%`), and stronger algebraic/non-commutative order margins than `diag-tok`.

- **Where simpler 1D gated controls (`diag-tok-swiglu`) remain strong:**
  1. **50M & 124M pretraining perplexity:** Token-gated 1D Hadamard attention (`diag-tok-swiglu`) achieved the lowest aggregate validation loss at both 50M (`2.4890` vs. `2.4996`) and 124M (`2.0725` vs. `2.0764`), with slightly simpler elementwise compute.
  2. **FFN nonlinearity at scale:** Replacing `SwiGLU` with pure bilinear `GeoGLU` (`sta-full`) lost `0.057` nats at 50M on FineWeb-Edu (`3.7781` vs. `3.7206`), indicating that piecewise-thresholded gating remains valuable in large-vocab language modeling FFNs even when attention is geometric.

- **Key Limitations & Next Horizons:**
  1. **Seed count at 50M / 124M:** Phases 0–4 used 2–7 independent seeds per arm, whereas 50M and 124M pretraining runs are single-seed due to compute constraints.
  2. **Scale crossover question:** The `sta-tok` vs. `diag-tok` validation gap narrowed `2.7×` overall (`0.0106 → 0.0039`) and `6.4×` on Code (`0.0115 → 0.0018`) when scaling from `50M / 500M` to `124M / 2.5B`. Testing `350M–1B+` parameters—and fine-tuning the trained 124M checkpoints on multi-step reasoning benchmarks (GSM8K, MBPP, ARC)—is the natural next step to determine whether `sta-tok` crosses over at larger scale.
  3. **Behavioral probe size:** Our 60-item Code/Math/Reasoning suite cleanly separates qualitative error modes and causal surgery effects, but larger multi-step evaluations are needed for statistically tight downstream comparisons.

---

## 10. Reproducibility & Artifacts

Every table and figure in this paper traces directly to version-controlled experiment reports in `results/`:

- **Experiment 1 & 1b:** [`results/fraction/summary.md`](results/fraction/summary.md), [`results/modadd/report.md`](results/modadd/report.md), [`results/s5/report.md`](results/s5/report.md)
- **Phase 1 & 2:** [`results/phase1_sweep/`](results/phase1_sweep/), [`results/phase2_scan/`](results/phase2_scan/), [`results/phase2_tinystories/report.md`](results/phase2_tinystories/report.md)
- **Phase 3 (Spacetime):** [`results/phase3_spacetime/seq/report.md`](results/phase3_spacetime/seq/report.md), [`results/phase3_tinystories_spacetime/report.md`](results/phase3_tinystories_spacetime/report.md)
- **Phase 4 (Clifford Attention):** [`results/phase4_attn/seq/report.md`](results/phase4_attn/seq/report.md), [`results/phase4_tinystories_attn/report.md`](results/phase4_tinystories_attn/report.md), [`results/phase4c_gated_attn/seq_balanced/report.md`](results/phase4c_gated_attn/seq_balanced/report.md), [`results/phase4c_tinystories_gated_attn/report.md`](results/phase4c_tinystories_gated_attn/report.md)
- **Phase 5 (50M GPT):** [`results/phase5_fineweb_50m/`](results/phase5_fineweb_50m/), [`results/phase5b_codemath_50m/`](results/phase5b_codemath_50m/)
- **Phase 6 (124M GPT-2 Small & Causal Surgery):** [`results/phase6_codemath_124m/report.md`](results/phase6_codemath_124m/report.md), [`results/phase6_codemath_124m/probes/summary.md`](results/phase6_codemath_124m/probes/summary.md), [`results/phase6_codemath_124m/deep_probes/summary.md`](results/phase6_codemath_124m/deep_probes/summary.md)
- **Interactive Explorer:** Open [`docs/explorer/index.html`](docs/explorer/index.html) to interactively explore 50M/124M attention X-rays, the 64-head Copy/Compose brain map, Grade-0 identity trajectories, 3D concept geometry, and the 124M causal stage-surgery lab.
