# Phase 4C: Gated-Residual Clifford Attention Sweep (`N=2500`, seeds `[1, 2, 3]`, `steps=2000`)

| Group | Architecture | Params | `s5_seq` ID (L=4) | `s5_seq` OOD (L=6) | `oh_pose` ID (L=4) | `oh_pose` OOD (L=6) | Mean Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Gated Attn | `std + swiglu` | 157,556 | 0.929±0.063 | 0.028±0.005 | 0.826±0.061 | 0.027±0.008 | 6.9 |
| A: Gated Attn | `diag-res-gate + swiglu` | 157,580 | 0.929±0.044 | 0.030±0.002 | 0.999±0.001 | 0.047±0.015 | 8.8 |
| A: Gated Attn | `scrambled-gate[Cl(3,0)] + swiglu` | 157,580 | 0.827±0.104 | 0.027±0.004 | 0.998±0.001 | 0.044±0.018 | 9.6 |
| A: Gated Attn | `geo-gate[Cl(3,0)] + swiglu` | 157,580 | 0.993±0.005 | 0.029±0.006 | 0.999±0.002 | 0.041±0.012 | 12.3 |
| A: Gated Attn | `sandwich-gate[Cl(3,0)] + swiglu` | 157,580 | 0.698±0.084 | 0.028±0.006 | 1.000±0.001 | 0.019±0.018 | 15.9 |
| A: Gated Attn | `geo-gate[Cl(3,1)] + swiglu` | 157,568 | 0.999±0.002 | 0.024±0.003 | 0.999±0.001 | 0.051±0.012 | 10.7 |
| A: Gated Attn | `scrambled-gate[Cl(4,0)] + swiglu` | 157,568 | 0.838±0.082 | 0.027±0.002 | 0.985±0.025 | 0.059±0.019 | 10.1 |
| B: Full Gated | `geo-gate[Cl(3,1)] + geoglu[Cl(3,1)]` | 161,060 | 0.997±0.003 | 0.024±0.003 | 1.000±0.001 | 0.037±0.008 | 13.3 |
