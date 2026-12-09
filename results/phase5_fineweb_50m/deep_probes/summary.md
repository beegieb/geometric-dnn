# Phase 5A Deep Geometric, Causal & CKA Probe Summary (50M FineWeb-Edu)

## 1. Zero-Shot Behavioral Probes (50M / 500M tokens)
| Arm | Val Loss | Induction Copy Acc | Negation Acc (Margin) | Tense Acc (Margin) | Entity Tracking Acc (Margin) | L7 Eff. Rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 3.7448 | **0.717** | 0.38 (-0.66) | 1.00 (+1.83) | 0.50 (+0.03) | 95.9 |
| `diag-swiglu` | 3.7153 | **0.849** | 0.38 (-0.26) | 1.00 (+1.57) | 0.62 (+0.04) | 95.7 |
| `sta-swiglu` | 3.7206 | **0.861** | 0.38 (-0.58) | 0.88 (+1.34) | 0.50 (+0.01) | 98.5 |
| `sta-full` | 3.7781 | **0.789** | 0.38 (-0.74) | 1.00 (+1.25) | 0.50 (+0.05) | 93.2 |

## 2. Causal Gate Ablations (Proving Copy vs. Compose Necessity)
| Arm | Intervention | Prose Loss | Prose PPL | Induction Copy Acc | Tense Margin | Negation Margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `sta-swiglu` | `learned` | 2.7558 | 15.73 | **0.861** | +1.34 | -0.58 |
| `sta-swiglu` | `force_copy_all` | 8.4332 | 4597.19 | **0.000** | -0.25 | -1.36 |
| `sta-swiglu` | `force_compose_all` | 9.8061 | 18144.09 | **0.000** | +0.22 | -0.51 |
| `sta-swiglu` | `ind_heads_to_compose` | 3.2318 | 25.33 | **0.562** | +2.21 | -0.47 |
| `sta-swiglu` | `early_layers_to_copy` | 7.9723 | 2899.52 | **0.000** | -1.55 | -1.58 |
| `diag-swiglu` | `learned` | 2.8574 | 17.42 | **0.849** | +1.57 | -0.26 |
| `diag-swiglu` | `force_copy_all` | 9.8868 | 19669.02 | **0.000** | -0.15 | -0.36 |
| `diag-swiglu` | `force_compose_all` | 8.8673 | 7096.10 | **0.000** | -0.35 | +0.63 |
| `diag-swiglu` | `ind_heads_to_compose` | 3.4814 | 32.51 | **0.498** | +2.71 | +0.35 |
| `diag-swiglu` | `early_layers_to_copy` | 8.1962 | 3627.14 | **0.000** | -0.24 | -0.83 |
| `sta-full` | `learned` | 2.9943 | 19.97 | **0.789** | +1.25 | -0.74 |
| `sta-full` | `force_copy_all` | 8.9342 | 7587.06 | **0.000** | -0.39 | -0.13 |
| `sta-full` | `force_compose_all` | 8.9734 | 7890.38 | **0.000** | +1.00 | -0.68 |
| `sta-full` | `ind_heads_to_compose` | 3.4886 | 32.74 | **0.569** | +2.55 | -0.39 |
| `sta-full` | `early_layers_to_copy` | 7.5053 | 1817.65 | **0.000** | -1.12 | -0.17 |

## 3. Layer-by-Layer Query Grade-0 Identity Concentration (`G0`, random = `0.0625`)
| Arm | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 0.071 | 0.064 | 0.073 | 0.050 | 0.064 | 0.056 | 0.046 | 0.050 |
| `diag-swiglu` | 0.061 | 0.060 | 0.056 | 0.070 | 0.055 | 0.068 | 0.058 | 0.050 |
| `sta-swiglu` | 0.665 | 0.627 | 0.591 | 0.526 | 0.281 | 0.342 | 0.289 | 0.187 |
| `sta-full` | 0.660 | 0.541 | 0.503 | 0.462 | 0.418 | 0.296 | 0.132 | 0.182 |

## 4. Cross-Model Representational Similarity (Linear CKA vs. `std-swiglu`)
| Pair | Emb | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std` vs `diag-swiglu` | 0.996 | 0.866 | 0.866 | 0.864 | 0.860 | 0.831 | 0.823 | 0.857 | 0.923 |
| `std` vs `sta-swiglu` | 0.996 | 0.864 | 0.869 | 0.870 | 0.859 | 0.824 | 0.803 | 0.867 | 0.919 |
| `std` vs `sta-full` | 0.995 | 0.835 | 0.819 | 0.818 | 0.808 | 0.760 | 0.781 | 0.830 | 0.915 |
| `diag` vs `sta-swiglu` | 0.997 | 0.887 | 0.881 | 0.896 | 0.891 | 0.891 | 0.881 | 0.856 | 0.930 |
