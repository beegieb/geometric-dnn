# GPT Scale-Up Report (124M)

- Dataset: 30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+ (GPT-2 BPE, `vocab=50,304`, `ctx=1024`)
- Total runs logged: `3`

## Summary (mean ± std across seeds)
| Arm | Params (Non-Emb) | Best Mix Loss | Val Prose | Val Code | Val Math | Steady Tok/s | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 123,588,864 (84,955,392) | **2.0863** | 3.4281 | **0.9590** | **2.0633** | 37,136 | 16803.1 |
| `diag-tok-swiglu` | 124,031,808 (85,398,336) | **2.0725** | 3.4116 | **0.9511** | **2.0460** | 151,574 | 2786.3 |
| `sta-tok-swiglu` | 124,031,808 (85,398,336) | **2.0764** | 3.4175 | **0.9529** | **2.0506** | 32,777 | 12705.7 |

## Validation Loss vs. Tokens Seen
| Arm | 105M | 419M | 734M | 1049M | 1468M | 1783M | 2097M | 2500M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `std-swiglu` | 3.1990 | 2.4735 | 2.3704 | 2.3030 | 2.2309 | 2.1831 | 2.1054 | 2.0863 |
| `diag-tok-swiglu` | 3.2207 | 2.4535 | 2.3498 | 2.2756 | 2.2022 | 2.1593 | 2.0917 | 2.0725 |
| `sta-tok-swiglu` | 3.2236 | 2.4635 | 2.3519 | 2.2794 | 2.2047 | 2.1598 | 2.0960 | 2.0764 |
