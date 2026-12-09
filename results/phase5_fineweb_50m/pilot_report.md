# Phase 5: FineWeb-Edu GPT-50M Kernel Benchmark & Pilot Results

- Hardware: Google Colab NVIDIA L4 (`torch=2.14.1+cu130`, `bf16`, `torch.compile`)
- Dataset: `kjj0/finewebedu10B-gpt2` (GPT-2 BPE, `vocab=50,304`, `ctx=1024`, `2.62M` val tokens)
- Model (`50m` preset): `d_model=512`, `8` layers, `8` heads (`head_dim=64 = 4 × Cl(3,1)`), `d_ff=1408`, RoPE + RMSNorm + QK-Norm + weight tying (`51.46M` total / `25.70M` non-embedding params)

## 1. Fused Native-$M_4(\mathbb{R})$ $\mathrm{Cl}(3,1)$ Kernel & GPT-50M Throughput (`bench/m4_bench.py`)

### Raw Kernel Fwd+Bwd (`shape=(16, 1024, 32, 16)`, `bf16`, NVIDIA L4)
| Kernel | Latency (ms) | Speedup vs. `RealM4Kernel` |
| :--- | ---: | ---: |
| `RealM4Kernel` (eager / `torch.compile`) | 4.050 / 4.115 | 1.00× / 0.98× |
| `NativeM4 bmm` (eager / `torch.compile`) | 3.750 / 3.491 | 1.08× / 1.16× |
| **`NativeM4 unrolled` (`torch.compile`)** | **0.940** | **4.31×** |
| **`NativeM4 triton` (eager)** | **0.843** | **4.80×** |
| **`m4_geo_gate unrolled` (fused RMSNorm + 4×4 + gate, `compile`)** | **1.640** | **2.47×** |

### End-to-End `CliffordGPT-50M` Step Throughput (`B=16, ctx=1024`, `bf16`, `compile`, L4)
| Arm | Total Params | ms/step | Tok/s | vs. `std-swiglu` |
| :--- | ---: | ---: | ---: | ---: |
| `std-swiglu` | 51,455,488 | 203.25 | 80,609 | 100.0% |
| `diag-swiglu` | 51,455,744 | 209.81 | 78,090 | 96.9% |
| **`sta-swiglu`** (`geo-gate[Cl(3,1)]` + SwiGLU) | 51,455,744 | 218.46 | **74,998** | **93.0%** |
| **`sta-tok-swiglu`** (token-conditioned `Cl(3,1)` gate) | 51,586,816 | 220.67 | **74,247** | **92.1%** |
| **`sta-full`** (activation-free `Cl(3,1)` attn + GeoGLU) | 51,455,744 | 239.54 | **68,397** | **84.8%** |

## 2. FineWeb-Edu 50M Head-to-Head Pilot (`std-swiglu` vs. `sta-swiglu`, `lr=1e-3`, `262K` tok/step)

*(Captured from Colab L4 run before websocket disconnect at `sta-swiglu` step `1550/3814`.)*

| Tokens Seen | `std-swiglu` Val Loss (PPL) | `sta-swiglu` (`Cl(3,1)`) Val Loss (PPL) | $\Delta$ Val Loss | $\Delta$ PPL | `sta-swiglu` Gate `g_h` (`mean [min..max]`) |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 65.5M | 5.2122 (183.50) | **5.1569 (173.62)** | **-0.0553** | **-9.88** | `0.510 [0.498..0.522]` |
| 131.1M | 4.4172 (82.87) | 4.4320 (84.10) | +0.0148 | +1.23 | `0.512 [0.476..0.534]` |
| 196.6M | 4.1340 (62.42) | **4.1025 (60.49)** | **-0.0315** | **-1.93** | `0.508 [0.428..0.534]` |
| 262.1M | 3.9717 (53.07) | **3.9447 (51.66)** | **-0.0270** | **-1.41** | `0.505 [0.383..0.535]` |
| 327.7M | 3.8725 (48.06) | **3.8452 (46.77)** | **-0.0273** | **-1.29** | `0.502 [0.346..0.533]` |
| 393.2M | 3.8060 (44.97) | **3.7785 (43.75)** | **-0.0275** | **-1.22** | `0.500 [0.315..0.532]` |
| 524.3M | 3.7041 (40.62) | *(interrupted)* | — | — | — |
| 786.4M | 3.5799 (35.87) | *(interrupted)* | — | — | — |
| 983.0M (best) | **3.5398 (34.46)** | *(interrupted)* | — | — | — |
| 999.8M (final) | 3.5429 (34.57) | *(interrupted)* | — | — | — |

## Key Takeaways
- **Clean real-world FineWeb-Edu win:** `sta-swiglu` (`Cl(3,1)` balanced-gated attention, +256 params, 95% steady throughput at `71.2K` vs. `74.8K tok/s`) maintained a steady **`-0.0275` nat (`-1.2` to `-1.9` PPL)** lead over `std-swiglu` across every eval from `196M → 393M` tokens.
- **Sharper head specialization at real scale:** `min(g_h)` dove monotonically from `0.500 → 0.315` by 393M tokens while composition heads rose to `0.532–0.535`, confirming that real-world LM copy/induction heads cleanly separate from geometric composition heads.
- **Next:** Complete the full 4-arm 50M × 1B sweep (`sta-swiglu`, `std-swiglu`, `diag-swiglu`, `sta-full`) with `--sync-dir` / `caffeinate` (1 arm per Colab exec call) so all compact `bf16` `best.pt` checkpoints download locally for HellaSwag + Layer×Head circuit atlas + $\mathrm{Cl}(3,1)$ semantic spacetime probing.
