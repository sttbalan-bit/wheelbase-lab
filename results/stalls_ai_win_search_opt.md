## Stall Finder: mock_ai_q24_m24_llm20ms (cpu)

- Warm total: **58.92 ms** | Cold total: **407.08 ms** | Unstaged: **0.3%** | Timer overhead: **0.60 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `search` | 38.08 ms | 1.51 ms | 64.8% | 34.46 ms | -3.62 ms | 2.83x | 1 | - |
| `generate` | 20.04 ms | 24.4 us | 34.1% | 20.08 ms | 35.7 us | 1.52x | 1 | - |
| `init` | 515.1 us | 117.8 us | 0.9% | 351.90 ms | 351.38 ms | 1.01x | 1 | - |
| `rerank` | 61.6 us | 3.9 us | 0.1% | 53.5 us | -8.1 us | 1.00x | 1 | - |
| `embed` | 36.5 us | 6.9 us | 0.1% | 149.1 us | 112.6 us | 1.00x | 1 | - |

**Biggest stall: search (64.8%, ceiling 2.83x).**
