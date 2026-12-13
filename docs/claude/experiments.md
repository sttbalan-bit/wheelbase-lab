# Experiments: the wheelbase as a decode accelerator

## Hypothesis
The wheelbase accelerates decode by hiding resuscitation stalls. Test it as a
real accelerator (wall-clock tokens/s) on **both CPU and GPU**, and tune its
controller to maximize the gain.

## How "speed" is measured (mechanism)
`eta = steady_work_ms / (steady_work_ms + recovery_penalty_ms)` (see
`coma-kv/engine/profiler.py:summary`). `recovery_penalty_ms` is the *extra* time a
decode step costs when a COLD INT2 block is woken ("resuscitation"). So:

> **eta gain ≈ the share of stall time the wheelbase removes.**
> Real speedup ≈ (stall time ÷ total decode time) × (fraction of stalls hidden).

The wheelbase only helps when the workload is **stall-bound**.

## Evidence so far

**Synthetic multi-hop (stall-bound by design) — wheelbase ON vs OFF:**
| Setting | eta gain | worst-stall reduction | source |
|---|---|---|---|
| CPU 28L/64 | 1.19× | 5.3× | `results/wheelbase_ab_cpu_28L.json` |
| CPU 8L/64, prefetch=1 | 1.21× | ~7× | `results/tune_prefetch1_cpu.json` |
| CPU 8L/64, prefetch=2 | 1.24× | ~6× | `results/tune_prefetch2_cpu.json` |
| **Colab T4 28L/64** | **1.48×** | **13.2×** | `results/wheelbase_ab_cpu_vs_t4.json` |

Trend: gain grows with faster compute (GPU stalls dominate more); 2-block prefetch
slightly beats 1-block on efficiency.

**Real model (Qwen2.5-0.5B, 2K ctx, CPU) — NOT yet an accelerator:**
| Config | ms/token | wheelbase eta |
|---|---|---|
| fp16 baseline | 170.6 | 100% |
| tiered, no skid | 186.8 | 100% |
| tiered, **with** skid | 190.3 | 100% |

(source: `coma-kv/results/benchmark_real_tiered_20261211.json`.) **eta is 100%
everywhere** → no cold-block wakeups occurred → the wheelbase had nothing to hide,
and the prefetch added small overhead (slightly slower). Ordinary 2K decode is
compute-bound, not stall-bound.

## The honest conclusion to date
The wheelbase is a **conditional** accelerator: it speeds decode **only in the
stall-bound regime** (long context + sparse/multi-hop access that wakes cold
blocks + compute fast enough that the stall dominates). It is not a free speedup
for ordinary short-context decode.

## Decisive next experiment (CPU + GPU)
Make a real/realistic decode actually enter the stall regime, then A/B wall-clock
tok/s with vs without the wheelbase:
1. **Trigger wakeups:** long context (≥16K) + sparse tiered decode
   (`full_materialization=False`) with multi-hop / passkey-style access, so
   `eta_off < 100%`. Confirm cold blocks wake before claiming anything.
2. **Measure wall-clock tok/s** (not just eta): warmup + best-of-N, CPU and Colab T4.
3. **Tune the controller** for max acceleration: `max_rec_token_equiv` (budget),
   `ema_alpha`, `prefetch_blocks`, `skid_capacity`. Budget/ema are NOT CLI-exposed
   in coma-kv → needs a small tuning harness here (`tools/tune_wheelbase.py`, TODO)
   that drives `engine/` directly and sweeps them.
4. **Report** the regime boundary: at what context / wakeup-density does the
   wheelbase cross from overhead to net accelerator, on CPU vs GPU.

## TODO
- [ ] `tools/tune_wheelbase.py` — sweep budget/ema/prefetch/skid against the engine.
- [ ] Long-context sparse real-model A/B (CPU local + Colab T4), wall-clock tok/s.
- [ ] Map the stall-bound regime boundary per hardware.
