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

(source: `coma-kv/results/benchmark_real_tiered_20261211.json`.) eta is exactly 100%
and worst N_rec exactly 0.0 in both tiered arms. **Correction (2026-12-13): this does
NOT show "no wakeups".** The profiler only sets its baseline on calm steps (no cold
wakeup). Sparse mode selects the top ~10% blocks every step from a mostly-COLD arena,
so likely *every* step wakes cold blocks; then the baseline is never set, each step
is compared with itself, the penalty is 0 and eta reads 100% by construction. Both
"no wakeups" and "wakeups every step" produce these numbers. Only the wall-clock
result is solid: skid-on was 1.9% slower than skid-off (190.3 vs 186.8 ms/token).
The real-model A/B must count wakeups directly (see `real-model-ab.md`).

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

## CPU tuning sweep (2026-12-13)
`tools/tune_wheelbase.py`, synthetic 8L/8192/64-step, 12 settings (ema × prefetch ×
skid-capacity); `results/tune_wheelbase_cpu.json`.
- eta gains sit in a **tight, noisy band 1.10–1.25×** — every setting helps, none dominates.
- Best eta gain **1.245×** at `ema=0.05, prefetch=2, cap=2`; best worst-stall reduction
  **13.8×** at `ema=0.3, prefetch=1, cap=2` (but lower eta). Best-eta ≠ best-stall.
- `prefetch=2` tends to raise eta; `ema_alpha` and `skid_capacity` effects are largely
  within CPU-timing noise. **Confirmed:** `max_rec_token_equiv` changes only
  `budget_violations`, not eta/stall (held at 1.5 here).
- Takeaway: tuning is a second-order lever on CPU. The first-order question —
  does it accelerate **real** decode — needs the long-context/GPU leg below.

## T4 tuning sweep (2026-12-13)
28L / 128 steps, 18 settings per context; `results/tune_wheelbase_t4_summary.json`
(best per context only; the full grid stayed on the Colab VM).

| ctx | best eta gain | best stall reduction | best ema/prefetch/cap |
|---|---|---|---|
| 8192 | 1.406× | 26.5× | 0.05 / 1 / 2 |
| 16384 | 1.348× | 23.2× | 0.3 / 1 / 4 |
| 32768 | 1.370× | 34.6× | 0.05 / 1 / 2 |

- **GPU gains are larger than CPU** (eta 1.35–1.41× vs 1.25×; stall 23–35× vs 14×),
  consistent with GPU decode being more stall-bound.
- **The gain does not grow with context** (flat ~1.35–1.41×). Expected for this
  workload: the hop schedule is fixed (2 jumps), so a longer context adds per-step
  work but no extra stalls. Testing the context question needs a workload whose
  wakeup count scales with context.
- **Best prefetch flips:** 1 block on T4 at every context, 2 blocks on CPU. A
  plausible reading is that on GPU the extra staged block costs more than it saves,
  but the CPU and T4 runs used different layers/steps, so this is not yet a clean
  hardware comparison.
- `ema_alpha=0.05` (a slow, stable baseline) wins at 2 of 3 contexts.

## Matched CPU sweep (28L / 128 steps, same grid as T4) — 2026-12-13
`results/tune_wheelbase_cpu28_ctx{8192,16384,32768}.json` (full grid, 18 settings each).

| ctx | CPU best gain | T4 best gain | CPU mean gain prefetch 1 vs 2 |
|---|---|---|---|
| 8K | 1.175× | 1.406× | 1.102× vs 1.108× |
| 16K | 1.163× | 1.348× | 1.107× vs 1.096× |
| 32K | 1.241× | 1.370× | 1.076× vs 1.093× |

- **GPU beats CPU on equal settings:** T4 best 1.35–1.41× vs CPU best 1.16–1.24×
  (CPU mean over all settings 1.10×, range 1.01–1.24×). The hardware gap is real.
- **On CPU the prefetch "flip" was noise.** Matched CPU runs average 1.095× (prefetch 1)
  vs 1.099× (prefetch 2). The earlier "2 blocks best on CPU" was a single best-of pick.
- **On T4 one setting keeps winning** (update after the 2nd T4 run): across 2 runs × 3
  contexts the best setting had prefetch=1 in 6/6, skid_capacity=2 in 5/6, ema=0.05
  in 5/6. If picks were random, 6/6 for prefetch=1 has ~1.6% odds, so T4 likely does
  prefer `ema=0.05, prefetch=1, cap=2`. Still best-of picks: confirm with per-knob
  means from the full T4 grid (JSONs on the Colab VM). Best-gain spread between the
  two T4 runs: about ±0.05× (1.35–1.44×).
- **No knob matters on CPU:** mean gain by ema 1.086–1.103×, by skid capacity
  1.093–1.102×, by prefetch 1.095–1.099×. All within noise. On CPU the benefit is the
  wheelbase being **on**, not how it is tuned (T4 may differ, see above).
- CPU worst-stall reduction swings 22–80× between contexts — too noisy to headline.

## Context-scaling wakeup workload (designed 2026-12-13)
`tools/workloads.py: build_scaling_workload` (same return shape as coma-kv's
`build_multihop_workload`, plus a `meta` dict). Self-check: `python tools/workloads.py`.
- Hops `H = round(rho × ctx / 1024)` (`rho` = `hops_per_1k_tokens`); `rho=0.5` gives
  4 / 8 / 16 hops at 8K / 16K / 32K.
- Fixed `num_steps` (128); hops spread evenly after a 20-step warmup, so eta stays
  comparable. Too many hops for the step budget are capped (`meta.capped`).
- Distinct, spread-out anchors, so an earlier wakeup can't make a later hop free.
- **Two sweeps:** (a) context 8K/16K/32K at fixed `rho` (wakeups scale with context);
  (b) `rho` 0.25/0.5/1.0 at fixed 16K (wakeup density without context change).
  Together they separate "longer context" from "more wakeups".
- **Validity gate:** OFF arm should show ~2H resuscitation events, ON ~H. If not, the
  run did not exercise the stall path and is not evidence.
- **Hypothesis:** if the wheelbase is a stall-hider, OFF eta falls as H grows and the
  ON/OFF gain grows with it, on both CPU and T4.
- **Watch for:** at 16 hops the arena's `max_active_blocks=32` and `skid_capacity`
  come under pressure (evictions) — that is realistic, but note it when reading results.
- Wiring into `tune_wheelbase.py` (`--workload scaling --rho`) waits until the
  running CPU sweep finishes, since each context re-reads that file.

## CPU scaling sweep (28L / 128 steps, 8 settings each) — 2026-12-13
`results/scaling_cpu_ctx*_rho*.json`. All 5 cells pass the wakeup gate exactly
(OFF events = 2H, ON = H). Means over the 8 settings:

| ctx | rho | hops | eta off | eta on | mean gain (sd) | best gain |
|---|---|---|---|---|---|---|
| 8K | 0.5 | 4 | 73.4% | 86.5% | 1.181× (0.05) | 1.266× |
| 16K | 0.25 | 4 | 70.7% | 84.0% | 1.190× (0.04) | 1.285× |
| 16K | 0.5 | 8 | 56.6% | 75.0% | 1.332× (0.09) | 1.476× |
| 16K | 1.0 | 16 | 38.8% | 59.3% | 1.538× (0.10) | 1.671× |
| 32K | 0.5 | 16 | 43.6% | 61.8% | 1.445× (0.17) | 1.638× |

- **The gain grows with the number of wakeups:** 4 → 8 → 16 hops gives 1.18–1.19× →
  1.33× → 1.45–1.54×, while eta without the wheelbase falls 71–73% → 57% → 39–44%.
  This is what a stall-hider should do, and it confirms the theory on CPU.
- **Context size itself does not matter; wakeup count does.** Same hops, different
  context: 4 hops at 8K vs 16K → 1.181× vs 1.190×; 16 hops at 16K vs 32K → 1.538× vs
  1.445× (32K is noisier, sd 0.17). The earlier "flat across context" result was
  because hops were fixed at 2.
- **It hides most, not all, of the stall.** eta with the wheelbase also falls as hops
  rise (86% → 59%), and the median per-event stall reduction drops from ~6.5× to
  ~4.5× at 16 hops — likely arena/skid pressure at high wakeup density.
- Caveats: synthetic workload; gain is the eta ratio, not wall-clock tokens/s; T4
  run of the same sweep still pending.

## Real-model probe (Qwen2.5-0.5B, CPU, 2K) — 2026-12-13
Full table and reasoning in `real-model-ab.md`. In short: sparse tiered decode wakes
cold blocks on **100%** of steps (~2.3 of 13 selected), so the profiler never gets a
calm baseline and the old eta=100% was an artifact. Skid ON cut cold wakeups only
~10% (self-check at 512 ctx: 23%), and speed was a tie (1.012×). On a real model the
limit is how well the prefetch policy guesses the next blocks, not the wheelbase idea.

## TODO
- [x] `tools/tune_wheelbase.py` — sweeps budget/ema/prefetch/skid against the engine.
- [x] Design the context-scaling wakeup workload (`tools/workloads.py`).
- [x] CPU scaling sweep: gain grows with wakeup count (1.18× → 1.54×).
- [x] Wire `--workload scaling` into the harness; run on CPU (T4 cell ready).
- [x] Run the same sweep on Colab T4 (`--device cuda`).
- [x] Matched CPU sweep (28L / 128 steps) so the prefetch flip is a clean hardware comparison.
- [x] A workload whose wakeup count scales with context, to test the context question.
- [x] Real-model wakeup probe; `tools/real_ab.py` built.
- [ ] Real-model A/B grid (CPU local + Colab T4), wall-clock tok/s; then a better
      next-block predictor.
- [ ] Map the stall-bound regime boundary per hardware.
