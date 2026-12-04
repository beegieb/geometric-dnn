# Algebra Dimension Sweep: `oh_pose` (`N=2500`, `d_model=64`, seeds `[1, 2, 3]`)

## Test Final Accuracy (mean ± std over fresh seeds)
| Arm | Cl(2, 0) (D=4) | Cl(3, 0) (D=8) | Cl(4, 0) (D=16) |
| :--- | ---: | ---: | ---: |
| `dense-geoglu` | 0.841±0.002 | 0.885±0.109 | 0.827±0.109 |
| `dense-geoglu-silu` | 0.841±0.022 | 0.892±0.091 | 0.855±0.039 |
| `dense-sandwich` | 0.834±0.121 | 0.800±0.106 | 0.771±0.071 |
| `scrambled-geoglu` | 0.870±0.068 | 0.857±0.056 | 0.924±0.092 |
| `clifford-bladegelu` | 0.535±0.106 | 0.500±0.031 | 0.412±0.079 |
| `scrambled-bladegelu` | 0.623±0.070 | 0.692±0.021 | 0.584±0.134 |

## Mean Runtime (s)
| Arm | Cl(2, 0) (D=4) | Cl(3, 0) (D=8) | Cl(4, 0) (D=16) |
| :--- | ---: | ---: | ---: |
| `dense-geoglu` | 6.4s | 6.7s | 8.4s |
| `dense-geoglu-silu` | 6.4s | 6.9s | 8.5s |
| `dense-sandwich` | 8.6s | 9.5s | 11.7s |
| `scrambled-geoglu` | 6.4s | 6.9s | 8.7s |
| `clifford-bladegelu` | 6.1s | 6.7s | 8.9s |
| `scrambled-bladegelu` | 6.2s | 6.8s | 9.0s |
