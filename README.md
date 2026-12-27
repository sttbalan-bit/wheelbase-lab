# Wheelbase Lab

**Thesis:** an adaptive controller we call the *wheelbase* — measure a steady-state
baseline, bound the disruptive/expensive work against a recovery budget tied to that
baseline, and predict batching gains with **Amdahl-capped, holdout-verified math**
(`time/item = c + s · ceil(N/M)/N [+ b · M]`). Every claim is proven (or withheld)
by a **with-vs-without A/B** and a **cold-vs-warm stage breakdown** (`wheelbase.stallfinder`).

Origin: `ComaKVWheelbaseProfiler` in the [`coma-kv`](https://github.com/sttbalan-bit/coma-kv)
repo (LLM KV-cache decode). This repo holds the cross-test methodology, the
**Whole-Test Stall Finder** (`wheelbase/stallfinder/`), runnable domain examples,
and verified results across GPU, CPU, disk I/O, and AI-search pipelines.

## StallFinder queue research

[Phases 35–42](research/stallfinder/README.md) test when a waiting job can safely move to a relief worker. The experimental scripts include a shared-pool comparison, clean workloads and replay checks. They run separately from the package and scoreboard.

## Verified Cross-Domain Scoreboard

| Domain | Hardware / Scale | Fitted `N_rec` | Holdout err | Predicted vs. Measured | Headline Result |
|---|---|---:|---:|---|---|
| **COMA-KV** (synthetic 28L, 64 steps) | Colab **T4** | — | — | — | **1.48×** eta gain, **13.2×** worst-stall cut |
| **gysim CRC32** (`PackedSim.run`) | Colab **T4** | `4.5` | `2.6–4.9%` | microbench | **5.7×** faster sim loop (`M=1 → M≥64`) |
| **Mock AI / RAG Search** (`24` queries, FTS5) | Windows CPU | `7.15` | `-1.1%` (`verified`) | **4.29×** pred → **4.10×** meas | **241.39 ms → 58.92 ms** (4.6% off pred) |
| **Mock AI / RAG Search** (`8` queries, LLM-bound) | Windows CPU | `6.42` | `-1.7%` (`verified`) | **1.26×** cap (`M=8`) | Flags `generate` (`72.8%`, ceiling `3.66×`) |
| **SQLite + FTS5** (`300` chunks, NTFS) | Windows CPU | `112.2` | `-27.6%` (`withheld`) | `upsert` ceiling `198.2×` | **38.740 s → 11.27 ms** (**3,437×** via batch+WAL+pool) |
| **SQLite + FTS5** (`150K` chunks, **`154.2 MB`**) | Colab Linux | `260.8` | **`-3.7%`** (`verified`) | **2.22×** pred → **2.25×** meas | **19.949 s → 7.911 s** (**2.52×** with `--defer-index`) |

## What `wheelbase.stallfinder` Does (~3 lines to adopt)
1. **Cold vs. warm isolation:** Run 1 in a fresh process (cold), repeats in a warm process — exposes one-time costs (synthesis, JIT, schema build) without order confounds.
2. **Boundary-accurate launch math (`fit.py`):** Exact discrete `ceil(N/M) / N` launch rates, relative-error WLS (`w = 1/y²`), guarded U-shaped saturation detection (`M* = sqrt(s/b)`), and Pareto-snapped `Rec M`.
3. **Fail-loud validity gates:** Holdout check (`> 15%` error → `withheld`), SHA-256 output digest check (mismatch → `unsafe`), flat-loop check (`no-response`), timer overhead calibration (`~0.5–0.9 µs/stage` CPU), and Amdahl fix ceilings.

```python
import wheelbase.stallfinder as sf

with sf.session("ingest", device="cpu") as s:
    with s.stage("init"): ...
    with s.loop("upsert", cycles=len(chunks), m=100) as lp:
        for i in range(0, len(chunks), lp.m): ...
    with s.stage("verify"): ...
    s.output(results)
```

```bash
python -m wheelbase.stallfinder selfcheck
python -m wheelbase.stallfinder run examples/sqlite_ingest_stalls.py \
  --repeats 5 --sweep-m 100 500 2500 10000 --holdout 5000 --loop upsert \
  --out results/stalls_sqlite.json -- --docs 50000 --batch-size 100
```

## Layout
```
CLAUDE.md                       map / rules (read first)
README.md                       this
wheelbase/stallfinder/          stage/loop timer, discrete WLS+saturation fit, runner, pytest plugin
examples/                       gysim_crc32_stalls.py, sqlite_ingest_stalls.py, mock_ai_search_stalls.py
tools/                          reusable A/B analyzers & harnesses (wheelbase_ab.py, real_ab.py, gysim_checks.py)
tests/stallfinder/              unit tests + selfcheck + pytester plugin test
docs/claude/*.md                architecture, workflows, experiments, status
results/*.json                  verified A/B runs + combined analyses
```
