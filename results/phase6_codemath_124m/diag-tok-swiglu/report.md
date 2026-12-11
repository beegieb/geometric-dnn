# GPT Scale-Up Report (124M)

- Dataset: 30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+ (GPT-2 BPE, `vocab=50,304`, `ctx=1024`)
- Total runs logged: `1`

## Summary (mean ± std across seeds)
| Arm | Params (Non-Emb) | Best Mix Loss | Val Prose | Val Code | Val Math | Steady Tok/s | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diag-tok-swiglu` | 124,031,808 (85,398,336) | **2.0725** | 3.4116 | **0.9511** | **2.0460** | 151,574 | 2786.3 |

## Validation Loss vs. Tokens Seen
| Arm | 105M | 419M | 734M | 1049M | 1468M | 1783M | 2097M | 2500M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diag-tok-swiglu` | 3.2207 | 2.4535 | 2.3498 | 2.2756 | 2.2022 | 2.1593 | 2.0917 | 2.0725 |
