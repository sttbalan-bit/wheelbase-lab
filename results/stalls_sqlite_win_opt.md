## Stall Finder: sqlite_ingest_d100_m300_wal (cpu)

- Warm total: **196.12 ms** | Cold total: **254.62 ms** | Unstaged: **6.3%** | Timer overhead: **1.30 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `verify` | 119.99 ms | 57.22 ms | 65.3% | 93.66 ms | -26.32 ms | 2.58x | 1 | - |
| `init` | 54.20 ms | 28.20 ms | 29.5% | 140.77 ms | 86.57 ms | 1.38x | 1 | - |
| `upsert` | 7.24 ms | 5.96 ms | 3.9% | 4.33 ms | -2.91 ms | 1.04x | 1 | tied |
| `parse_chunk` | 2.30 ms | 1.24 ms | 1.3% | 15.55 ms | 13.25 ms | 1.01x | 1 | tied |

**Biggest stall: verify (65.3%, ceiling 2.58x).**
