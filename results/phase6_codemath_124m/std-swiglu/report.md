# GPT Scale-Up Report (124M)

- Dataset: 30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+ (GPT-2 BPE, `vocab=50,304`, `ctx=1024`)
- Total runs logged: `1`

## Summary (mean ± std across seeds)
| Arm | Params (Non-Emb) | Best Mix Loss | Val Prose | Val Code | Val Math | Steady Tok/s | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 123,588,864 (84,955,392) | **2.0863** | 3.4281 | **0.9590** | **2.0633** | 37,136 | 16803.1 |

## Validation Loss vs. Tokens Seen
| Arm | 105M | 419M | 734M | 1049M | 1468M | 1783M | 2097M | 2500M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 3.1990 | 2.4735 | 2.3704 | 2.3030 | 2.2309 | 2.1831 | 2.1054 | 2.0863 |
