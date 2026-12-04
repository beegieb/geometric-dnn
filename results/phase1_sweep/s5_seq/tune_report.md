# Val-Only Tune Report: `s5_seq` (`Cl(3, 0)`, `N=4000`, `L=4`, `steps=2000`)

| Arm | Best lr | Best wd | Best Val Final | Test Final (logged) | Params | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense-gelu` | `0.01` | `0.5` | **0.994** | 0.989 | 157,688 | 5.6 |
| `dense-swiglu` | `0.01` | `0.5` | **1.000** | 0.999 | 157,556 | 5.5 |
| `dense-geoglu` | `0.01` | `0.5` | **1.000** | 0.999 | 156,392 | 6.3 |
| `dense-geoglu-silu` | `0.01` | `0.5` | **1.000** | 1.000 | 156,392 | 6.4 |
| `dense-sandwich` | `0.01` | `0.5` | **0.938** | 0.926 | 156,392 | 9.2 |
| `scrambled-geoglu` | `0.01` | `0.5` | **0.990** | 0.992 | 156,392 | 6.4 |
