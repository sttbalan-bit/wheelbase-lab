## Stall Finder: sqlite_ingest_d100_m1 (cpu)

- Warm total: **38.740 s** | Cold total: **37.081 s** | Unstaged: **0.1%** | Timer overhead: **0.90 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `upsert` | 38.544 s | 2.034 s | 99.6% | 36.647 s | -1.897 s | 198.20x | 1 | - |
| `init` | 159.89 ms | 73.20 ms | 0.4% | 394.08 ms | 234.19 ms | 1.00x | 1 | - |
| `verify` | 7.35 ms | 3.24 ms | 0.0% | 7.02 ms | -329.5 us | 1.00x | 1 | - |
| `parse_chunk` | 3.23 ms | 59.6 us | 0.0% | 11.47 ms | 8.23 ms | 1.00x | 1 | - |

| Loop | c (us/cyc) | s (us) | N_rec | Rec M | Holdout err | Pred whole-test | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `upsert` | 1064.99 | 119495.95 | 112.20 | - | -27.6% | 70.38x | withheld |

**Warnings:**
- loop 'upsert': held-out error 27.6% > 15% (formula does not fit here)

**Biggest stall: upsert (99.6%, ceiling 198.20x).**
**Batching upsert: withheld (held-out error 27.6%, formula does not fit here).**
