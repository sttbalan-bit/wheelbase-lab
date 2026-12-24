## Stall Finder: mock_ai_q8_m1_llm200ms (cpu)

- Warm total: **275.18 ms** | Cold total: **570.73 ms** | Unstaged: **0.1%** | Timer overhead: **0.50 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `generate` | 200.05 ms | 42.4 us | 72.8% | 200.07 ms | 20.9 us | 3.66x | 1 | - |
| `search` | 74.22 ms | 1.01 ms | 27.0% | 73.62 ms | -598.8 us | 1.37x | 1 | - |
| `init` | 485.2 us | 131.4 us | 0.2% | 296.56 ms | 296.07 ms | 1.00x | 1 | - |
| `rerank` | 30.7 us | 2.3 us | 0.0% | 35.5 us | 4.8 us | 1.00x | 1 | - |
| `embed` | 18.9 us | 5.7 us | 0.0% | 49.5 us | 30.7 us | 1.00x | 1 | - |

| Loop | c (us/cyc) | s (us) | N_rec | Rec M | Holdout err | Pred whole-test | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `search` | 1240.88 | 7969.36 | 6.42 | 8 | -1.7% | 1.26x | verified |

**Biggest stall: generate (72.8%, ceiling 3.66x).**
**Batching search: predicted 1.26x whole-test (recommend M=8), held-out error 1.7% (verified).**
