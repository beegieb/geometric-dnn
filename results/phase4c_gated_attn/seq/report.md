# Phase 4C: Gated-Residual Clifford Attention Sweep (`N=2500`, seeds `[1, 2, 3]`, `steps=2000`)

| Group | Architecture | Params | `s5_seq` ID (L=4) | `s5_seq` OOD (L=6) | `oh_pose` ID (L=4) | `oh_pose` OOD (L=6) | Mean Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Gated Attn | `std + swiglu` | 157,556 | 0.923±0.065 | 0.023±0.002 | 0.827±0.058 | 0.029±0.004 | 6.7 |
| A: Gated Attn | `diag-res-gate + swiglu` | 157,580 | 0.921±0.075 | 0.022±0.009 | 0.831±0.050 | 0.030±0.007 | 7.3 |
| A: Gated Attn | `scrambled-gate[Cl(3,0)] + swiglu` | 157,580 | 0.907±0.036 | 0.023±0.003 | 0.859±0.022 | 0.029±0.014 | 8.2 |
| A: Gated Attn | `geo-gate[Cl(3,0)] + swiglu` | 157,580 | 0.909±0.048 | 0.025±0.003 | 0.878±0.039 | 0.026±0.014 | 10.4 |
| A: Gated Attn | `sandwich-gate[Cl(3,0)] + swiglu` | 157,580 | 0.887±0.049 | 0.025±0.009 | 0.819±0.044 | 0.021±0.004 | 13.5 |
| A: Gated Attn | `geo-gate[Cl(3,1)] + swiglu` | 157,568 | 0.887±0.052 | 0.026±0.006 | 0.853±0.049 | 0.029±0.008 | 9.1 |
| A: Gated Attn | `scrambled-gate[Cl(4,0)] + swiglu` | 157,568 | 0.892±0.054 | 0.025±0.010 | 0.859±0.058 | 0.034±0.014 | 8.4 |
| B: Full Gated | `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` | 161,060 | 0.797±0.173 | 0.026±0.008 | 0.883±0.072 | 0.027±0.018 | 11.4 |
