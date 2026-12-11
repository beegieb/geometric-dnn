# GPT Scale-Up Report (124M)

- Dataset: 30% FineWeb-Edu + 35% CodeParrot Python + 35% FineMath-4+ (GPT-2 BPE, `vocab=50,304`, `ctx=1024`)
- Total runs logged: `1`

## Summary (mean ± std across seeds)
| Arm | Params (Non-Emb) | Best Mix Loss | Val Prose | Val Code | Val Math | Steady Tok/s | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sta-tok-swiglu` | 124,031,808 (85,398,336) | **2.0764** | 3.4175 | **0.9529** | **2.0506** | 32,777 | 12705.7 |

## Validation Loss vs. Tokens Seen
| Arm | 105M | 419M | 734M | 1049M | 1468M | 1783M | 2097M | 2500M |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sta-tok-swiglu` | 3.2236 | 2.4635 | 2.3519 | 2.2794 | 2.2047 | 2.1598 | 2.0960 | 2.0764 |
