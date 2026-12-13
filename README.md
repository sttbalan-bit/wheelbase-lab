# Wheelbase Lab

**Thesis:** an adaptive controller we call the *wheelbase* — measure a steady-state
baseline, bound the disruptive/expensive work against a recovery budget tied to that
baseline, and adapt scheduling — **makes runs faster**, and the idea generalizes
beyond its origin. Every adaptation is proven (or refuted) by a **with-wheelbase vs
without-wheelbase A/B**.

Origin: `ComaKVWheelbaseProfiler` in the [`coma-kv`](https://github.com/sttbalan-bit/coma-kv)
repo (LLM KV-cache decode). This repo holds the cross-test methodology, a reusable
A/B analyzer, and the results.

## First evidence — COMA-KV 4K→32K decode (28 layers, 64 steps)

Wheelbase OFF vs ON (WARM-INT4 skid-buffer prefetch the profiler governs):

| Hardware | Decode efficiency (eta) gain | Worst-case stall (N_rec) reduction |
|---|---|---|
| CPU (matched) | **1.19×** | **5.3×** |
| Colab **T4** | **1.48×** | **13.2×** |

**Key result:** the gain is *larger on faster hardware*. On GPU the per-step compute
is cheap, so a resuscitation stall is a bigger share of each step — hiding it with the
wheelbase pays proportionally more. The speed-up theory holds and strengthens with
faster compute. Data: [`results/wheelbase_ab_cpu_vs_t4.json`](results/wheelbase_ab_cpu_vs_t4.json).

## Method (the standing rule)
1. Re-express the core idea for the test at hand (decode loop, sim step, build/CI,
   request loop…). See `docs/claude/architecture.md`.
2. Run baseline (wheelbase OFF) and instrumented (ON), otherwise identical.
3. `python tools/wheelbase_ab.py <results.json>` → per-context eta gain + stall
   reduction + means. Save the run JSON under `results/`.

## Layout
```
CLAUDE.md                  map / rules (read first)
README.md                  this
docs/claude/*.md           architecture, workflows, status
tools/wheelbase_ab.py      reusable with/without A/B analyzer
results/*.json             A/B runs + combined analyses
```
