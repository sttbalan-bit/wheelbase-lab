## Stall Finder: mock_ai_q24_m1_llm20ms (cpu)

- Warm total: **241.39 ms** | Cold total: **476.33 ms** | Unstaged: **0.1%** | Timer overhead: **0.60 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `search` | 220.47 ms | 1.73 ms | 91.5% | 223.75 ms | 3.28 ms | 11.54x | 1 | - |
| `generate` | 20.04 ms | 29.6 us | 8.3% | 20.06 ms | 24.2 us | 1.09x | 1 | - |
| `init` | 477.6 us | 271.6 us | 0.2% | 231.90 ms | 231.42 ms | 1.00x | 1 | - |
| `rerank` | 58.8 us | 11.0 us | 0.0% | 67.1 us | 8.3 us | 1.00x | 1 | - |
| `embed` | 35.4 us | 14.8 us | 0.0% | 127.5 us | 92.1 us | 1.00x | 1 | - |

| Loop | c (us/cyc) | s (us) | N_rec | Rec M | Holdout err | Pred whole-test | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` | 1135.86 | 8119.01 | 7.15 | 24 | -1.1% | 4.29x | verified |

**Biggest stall: search (91.5%, ceiling 11.54x).**
**Batching search: predicted 4.29x whole-test (recommend M=24), held-out error 1.1% (verified).**
