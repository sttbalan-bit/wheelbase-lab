## Stall Finder: sqlite_ingest_d100_m300_wal_pool (cpu)

- Warm total: **11.27 ms** | Cold total: **263.54 ms** | Unstaged: **6.1%** | Timer overhead: **0.50 us/stage**

| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `upsert` | 4.06 ms | 3.55 ms | 38.4% | 3.33 ms | -739.2 us | 1.56x | 1 | tied |
| `init` | 3.46 ms | 490.4 us | 32.6% | 245.99 ms | 242.54 ms | 1.44x | 1 | tied |
| `verify` | 1.90 ms | 1.23 ms | 17.9% | 1.62 ms | -281.7 us | 1.20x | 1 | tied |
| `parse_chunk` | 1.17 ms | 34.0 us | 11.0% | 12.46 ms | 11.29 ms | 1.12x | 1 | tied |

**Biggest stall: upsert (38.4%, ceiling 1.56x).**
