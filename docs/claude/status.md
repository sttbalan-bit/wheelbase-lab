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
- **Real-model reality check (corrected):** Qwen2.5-0.5B @2K ctx CPU: skid-on 1.9%
  *slower* than skid-off by wall clock (190.3 vs 186.8 ms/token). The `eta=100%` there
  is ambiguous — likely a profiler artifact (no calm step → no baseline → penalty 0),
  not proof of "no wakeups". Real-model A/B must count wakeups directly
  (`docs/claude/real-model-ab.md`).
- **CPU prefetch tuning:** 2-block ≳ 1-block on eta gain (1.24× vs 1.21×).
  `results/tune_prefetch{1,2}_cpu.json`.

- **Tuning sweeps done (CPU + T4):** CPU best 1.245× eta; T4 best 1.35–1.41× eta and
  23–35× stall reduction, flat across 8K–32K context. Best prefetch is 1 block on T4,
  2 on CPU (configs differ, so not yet clean). See `docs/claude/experiments.md`.

- **Matched CPU sweep (28L/128):** CPU best 1.16–1.24× vs T4 1.35–1.41× → GPU advantage
  confirmed. Prefetch 1 vs 2 makes no difference (1.095× vs 1.099×); the earlier "flip"
  was noise on CPU. On CPU no knob matters beyond noise. On T4 a 2nd run picked
  `ema=0.05, prefetch=1, cap=2` as best at all 3 contexts → T4 may prefer it (confirm
  with full-grid means).

- **CPU scaling sweep: theory confirmed on CPU.** Gain grows with wakeup count:
  4 hops 1.18×, 8 hops 1.33×, 16 hops 1.45–1.54×; all wakeup gates pass. Context
  size alone does not change the gain; wakeup count does.

- **Real-model probe (CPU, 0.5B, 2K):** cold blocks wake on 100% of steps (~2.3/step),
  so the old eta=100% was an artifact (no calm step → no baseline). Skid ON cuts cold
  wakeups only ~10% → speed tie (1.012×). The prefetch policy (neighbours of last
  step's blocks) predicts poorly; that, not the wheelbase idea, limits real decode.
  `tools/real_ab.py` built and self-checked.

- **Oracle ceiling (CPU, 0.5B, 2K/4K):** removing every cold wakeup saves at most
  1.05–1.13×. Prefetch arms B/C only reach ~1/3 of that → ties. CPU prefetch work stopped;
  passkey + margin sweep shelved. Redesign: wheelbase as a measuring tool (stall share,
  oracle ceiling) and the N_rec/eta formula tested in gysim (see below).

## Next steps
0. **gysim checks (user-approved 2026-12-13):** (a) monitor on vs off run time; (b) flush vs
   backpressure+skid: formula N_rec/eta vs monitor; (c) cycles-per-launch sweep M: fit
   eta = M/(M+N_rec), predict an unmeasured M. Env: `E:\gpu-yosys-sim\.venv`;
   YoWASP cache moved to `D:\re-suite\cache\YoWASP` (user env `YOWASP_CACHE_DIR`).
1. Run the scaling-workload sweep on T4 (cell in `workflows.md`) to see if the same
   trend holds, and how much steeper it is on GPU.
2. ~~Real-model CPU grid A/B~~ done: all 6 cells tie (B/A 0.966–1.002×), cold cut only
   5–14% and shrinking with context; NLL A = B. Now running arm C,
   the margin next-block predictor (`tools/predictors.py`; synthetic −33% cold vs
   −13% for the shipped rule), on CPU and T4 (cell in `workflows.md` includes C).
3. Passkey A/B with arm C (design in `real-model-ab.md`): one unpredictable jump,
   phase-split metrics, key-block recall gate. Built (`--workload passkey`); real-model
   self-check queued after the arm-C grid; grid not run.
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

## gysim checks (2026-12-13) — `results/gysim_checks_cpu.json`, `tools/gysim_checks.py`
- (a) Monitor on vs off: 2.78x slower with it on. A profiler only adds time.
- (b) Formula vs RTL (K=2/4/8, flush vs hold): as written M/(M+N_rec) is off by 10-25 pts.
  With the stall term, M/(M+N_rec+D), error 0.3 pts mean / 0.6 max wherever bursts are longer
  than the pipe. Hold (elastic) pipes recover in 0 cycles, as predicted. Fails when bursts are
  shorter than the pipe (waits stack: 12-16 cycles vs 4-8 predicted).
- (c) Cycles per launch on CPU: launch overhead ~0.3 cycles -> batching changes speed <=1.3x
  (M=1 vs best), nothing beyond M~8. GPU (Colab) untested; that is where it could matter.
- (c) on **T4 GPU**: launch cost = 4.52 cycles (CPU 0.3). Batching M=1 -> M>=64 cuts
  893 -> ~155-160 us/cycle = **5.6-5.8x faster tests**. Formula time = c(1 + N_rec/M), fitted
  on 5 M values, predicted the 3 held-out M within 2.6-4.9%. Rule: M >= ~10 x N_rec (~45-64)
  gets >= 90% of the gain. This is a real, predicted test speed-up: from batching, not from the
  profiler. Likely the gysim/Colab speed-up the user saw (fast seed replay = bigger M).

## Whole-Test Stall Finder (2026-12-15) — `wheelbase/stallfinder/`
- Implemented Tasks 1–7 per `docs/superpowers/plans/2026-12-13-stall-finder.md`:
  - `pyproject.toml`, `wheelbase/stallfinder/{core,fit,report,_worker,runner,selfcheck,__main__,pytest_plugin}.py`
  - Unit tests in `tests/stallfinder/` covering core timer, launch-cost fit, summary/gates, runner/worker, selfcheck, and pytest plugin.
  - Integrations: `examples/gysim_crc32_stalls.py`, `tools/real_ab.py --stalls`, and Colab T4 cell in `docs/claude/workflows.md`.
- Verified on CPU: `python -m wheelbase.stallfinder selfcheck` passes all 5 checks (`overhead_us = 0.92`, `< 20 us`); all unit tests pass.
- Pending local/Colab runs:
  1. `python -m pytest -q tests/stallfinder` on Windows Python 3.13 (including `pytester` plugin test).
  2. `E:\gpu-yosys-sim\.venv\Scripts\python.exe -m pip install -e E:\wheelbase-lab --no-deps` and CPU `gysim_crc32_stalls.py` run.
  3. `python tools/real_ab.py --self-check --stalls` smoke check on local COMA-KV.
  4. Colab T4 cell in `docs/claude/workflows.md` for CRC32 4096 & 262144 lanes.

## Cross-Domain Validation & Fit Upgrades (2026-12-24)
- **Upgraded `wheelbase/stallfinder/fit.py` & `report.py`:**
  - Exact discrete launch rate `ceil(N / M) / N` (eliminates partial-batch ceiling error on non-divisible `M`).
  - Relative-error WLS (`w_i = 1 / y_i^2`) for high-dynamic-range sweeps (`1000x` range: `+7.11% -> -0.08%`).
  - Guarded U-shaped saturation fit (`y = c + s*x(M) + b*M`, interior optimum `M* = sqrt(s/b)`).
  - Pareto-snapped `recommend_m` (smallest `M` achieving the same discrete launch count).
  - All 28 unit tests + `selfcheck` (`0.90 us/stage`) pass.
- **SQLite + FTS5 (`examples/sqlite_ingest_stalls.py`) — Windows NTFS (`100 docs = 300 chunks`):**
  - Baseline (`M=1`, `DELETE`/`FULL`): `38.740 s` warm (`upsert` `38.544 s`, 99.6%, ceiling `198.20x`, `N_rec = 112.2`, `s = 119.5 ms/commit`, holdout `-27.6%` honestly `withheld`).
  - Batch + WAL (`M=300`, `--wal`): `196.12 ms` (**197.5x**); exposed `verify` close-time WAL checkpoint fsync (`119.99 ms`, 65.3%, ceiling `2.58x`).
  - + Connection pool (`--pool`): **`11.27 ms`** (**3,437x** cumulative); all 4 stages `tied` (`<= 1.56x` ceiling).
- **Mock AI / RAG Search (`examples/mock_ai_search_stalls.py`) — Windows CPU:**
  - Search-bound (`24` queries, `8 ms` RTT, `20 ms` LLM): `N_rec = 7.15`, `Rec M = 24`, holdout `-1.1%` (`verified`). Predicted **4.29x**, measured **4.10x** (`241.39 ms -> 58.92 ms`, 4.6% error).
  - LLM-bound (`8` queries, `8 ms` RTT, `200 ms` LLM): discrete fit passed `M=6` holdout at **`-1.7%`** (`verified`, down from `+22.9%` `withheld` under old `1/M`), flagged `generate` (`72.8%`, ceiling `3.66x`).
- **Large SQLite + FTS5 DB — Colab Linux (`50,000 docs = 150,000 chunks`, `154.2 MB`):**
  - Arm 1 Base (`M=100`, `DELETE`/`FULL`): `19.949 s` warm (`upsert` `15.605 s`, 78.2%), `c = 27.92 us/row`, `s = 7.28 ms/commit`, `N_rec = 260.79`, `Rec M = 2344`, holdout `M=5000` **`-3.7%` (`verified`)**, predicted **`2.22x`**.
  - Arm 2 WAL + Pool (`M=10,000`): `8.862 s` (**`2.25x` measured vs. `2.22x` predicted — 1.3% error!**).
  - Arm 3 + Deferred FTS5 (`--defer-index`): **`7.911 s`** (**`2.52x`** cumulative); `upsert` dropped **26.2x** (`15.605 s -> 595.10 ms`, 7.5%), exposing `index_build` (`2.941 s`, 37.2%, ceiling `1.59x`).
  - Note: warm `init` (`2.28-3.15 s` vs. `19-51 ms` cold) reflects `DELETE` teardown of 150K rows from the prior repeat.
- **Pending:** Push updated `wheelbase/`, `examples/`, `README.md`, and verified result JSONs to GitHub; optional T4 `real_ab.py --oracle --device cuda` ceiling check for COMA-KV.
