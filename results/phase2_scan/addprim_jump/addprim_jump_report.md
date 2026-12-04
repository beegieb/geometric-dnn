# SCAN Sweep: `addprim_jump` (`Cl(3, 0)`, `d=96`, `L=3`, seeds `[1, 2, 3]`, `steps=2000`)

## Official Test Exact Sequence Match Accuracy (mean ± std, greedy autoregressive)
| Arm | (lr, wd) | Params | N=2000 | Mean Time (s) |
| :--- | :--- | ---: | ---: | ---: |
| `dense-gelu` | `(0.001, 0.2)` | 344,256 | 0.000±0.000 | 17.6 |
| `dense-swiglu` | `(0.003, 0.2)` | 344,640 | 0.000±0.000 | 17.9 |
| `dense-geoglu` | `(0.003, 0.2)` | 344,640 | 0.000±0.001 | 25.7 |
| `dense-sandwich` | `(0.003, 0.05)` | 344,640 | 0.001±0.001 | 41.8 |
| `scrambled-geoglu` | `(0.003, 0.2)` | 344,640 | 0.000±0.000 | 57.6 |

## Test Token Accuracy (mean ± std, teacher-forced)
| Arm | N=2000 |
| :--- | ---: |
| `dense-gelu` | 0.686±0.028 |
| `dense-swiglu` | 0.703±0.013 |
| `dense-geoglu` | 0.697±0.011 |
| `dense-sandwich` | 0.671±0.013 |
| `scrambled-geoglu` | 0.696±0.007 |
