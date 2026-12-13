# Status: where the project stands

Last updated: 2026-12-13. **Update at the end of any session that changes results,
code state, or plans** (keep short; move old items to the Done log).

## Current state
- Repo created 2026-12-13 as a separate home for the wheelbase research, split out
  of `coma-kv` (we continue here, not on `coma-kv` main).
- **COMA-KV decode A/B validated** (28 layers, 64 steps, wheelbase OFF vs ON):
  - CPU (matched post-fix run): mean eta **1.19×**, worst-stall **5.3×** smaller.
  - Colab **T4**: mean eta **1.48×**, worst-stall **13.2×** smaller.
  - Insight: gain grows with faster hardware (a stall is a bigger share of each GPU step).
  - Artifacts: `results/wheelbase_ab_cpu_vs_t4.json`, `results/wheelbase_ab_cpu_28L.json`.
- Analyzer `tools/wheelbase_ab.py` in place (`--self-test` passes).

## Accelerator research (2026-12-13)
- **Mechanism understood:** `eta` = share of stall time hidden (not raw throughput);
  wheelbase helps only when decode is **stall-bound**. See `docs/claude/experiments.md`.
- **Real-model reality check:** Qwen2.5-0.5B @2K ctx CPU shows `eta=100%` for all
  configs (no cold-block wakeups) → skid prefetch is slightly *slower* there, not an
  accelerator. The synthetic wins come from engineered stalls. Honest conclusion:
  conditional accelerator (stall-bound regime only).
- **CPU prefetch tuning:** 2-block ≳ 1-block on eta gain (1.24× vs 1.21×).
  `results/tune_prefetch{1,2}_cpu.json`.

## Next steps
1. Build `tools/tune_wheelbase.py` to sweep budget/ema/prefetch/skid vs the engine.
2. Long-context sparse real-model A/B (CPU + Colab T4), **wall-clock tok/s**, in the
   stall-bound regime; map where the wheelbase crosses from overhead to accelerator.
3. **Pull the T4 raw JSON** (`colab_wheelbase_ab.json`) off the Colab VM into
   `results/` — combined artifact currently embeds pasted numbers.
2. **Adapt the core idea to a non-COMA-KV test** (first candidate: a gym/sim loop,
   where the speed-up was also seen) and run its with/without A/B.
3. 128-step COMA-KV variant on T4 for a longer-run confirmation.
4. Decide GitHub remote (name + visibility) and push.

## Known-bad (never cite)
- `kv_saved_pct` / byte savings from COMA-KV tiered runs (flagged known-bad in the
  coma-kv repo). This research uses eta / N_rec only.
- `baseline_hot_tpot_ms` as a speed number — noisy; needs warmup + best-of-N.

## Done log
- 2026-12-13: repo bootstrapped (CLAUDE.md map, docs/claude, analyzer, README);
  imported the CPU-vs-T4 A/B results from the coma-kv session.
