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

## Stall finder (2026-12-13)
- `wheelbase.stallfinder` integrated: `examples/gysim_crc32_stalls.py`, `tools/real_ab.py --stalls`.
- CPU crc32 (4096 lanes): synth 71% of warm time (cold 3.0 s, one-time 2.4 s), sim 25%;
  loop sim "verified" (c=0.0029, s=0.00027); already batched (M=65 >= recommended M 1), so no batching gain.
  `results/stalls_crc32_cpu.{json,md}`. Next: run the Colab cell (workflows.md) for T4.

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

## 2026-12-13: stall finder on new test types (CPU)
| test | biggest stall | batching verdict |
|---|---|---|
| gysim crc32 | synth 70% | already batched (M=65), no gain, verified |
| gysim Hamming(7,4)x8 decoder | synth 45% | sim time does not respond to M |
| gysim 802.11 scrambler | synth 61% | already batched (M=129), no gain, verified |
| gysim 8-tap FIR | sim 51% | sim time does not respond to M |
| airflow LBM, NACA 0012, 16 angles | solve 100% | first run "unsafe" = outputs differed across M (float last bits; digest now rounds lift to 1e-4); with k*M term: verified, rec M 5, held-out 4.6%, predicted 1.85x |
Airflow on CPU is U-shaped in M (ms/case: M1 153, M2 98, M4 83, M8 95, M16 126): batching helps to M=4
(1.85x) then cache pressure hurts; the 2-term formula cannot model this (held-out -36%).
Known quirk: a stage at ~100% share prints a huge ceiling (1/(1-share)); cosmetic.
T4 cells: workflows.md "gysim communication blocks" and "airflow test". Not yet run.
Formula tweak for the U-curve (tools/aero_u_fit.py, results/aero_u_fit_cpu.json): t(M) = c(1 + N_rec/M) + k*M.
Fit on M = 1, 2, 16 only; held-out M = 3, 4, 6, 8, 12: original formula off by up to 41% and says "bigger M is
always better"; tweaked formula within 3-12% (under the 15% bar) and predicts best M = sqrt(c*N_rec/k) = 4.4
(measured best 4, 1.75x over M=1). Now in wheelbase/stallfinder/fit.py: k*M used with >= 3 M when k > 0 and the 2-term fit misses by > 5%; with k > 0 a smaller M can be recommended.
T4 comms blocks (user run): results/stalls_comms_t4_summary.md. Sim loop only 3-22% of warm time on GPU;
stalls are stimulus generation (Hamming 94% at 64K lanes), synth (FIR), Python checker (scrambler 64K),
plus ~1.7 s one-time CUDA/JIT start. No batching gain anywhere.

### Next (as of 2026-12-13, branch `stall-finder`, pushed, not merged)
- User to run on T4 and paste back: airflow cell (workflows.md "airflow test"), and the scrambler+Hamming
  re-check (stimulus now on GPU; scrambler checker vectorised via period-127 keystream table).
- Expect Hamming 64K: stimulus 13.3 s -> small, total ~14 s -> ~1.5 s; scrambler 64K checker 0.88 s -> small.
- Then: decide merge of `stall-finder` into main (user's call); consider FIR synth cost and the 1.7 s CUDA start.
- Cosmetic: a stage at ~100% share prints a huge fix ceiling.
T4 airflow (results/stalls_aero_t4_summary.md): 48x128 grid launch-bound, N_rec 30, held-out 7.3%,
batching all 16 angles predicted ~10.8x; 192x512 N_rec 0.12, 1.06x. Report bugs fixed (M capped at
cycles; gain scales measured loop seconds by the model ratio; ceiling >100x printed as ">100x").
T4 after GPU stimulus/checker fixes: Hamming 64K 14.18 -> 1.15 s (12.3x), scrambler 64K 1.85 -> 0.62 s
(2.98x). Synth is now the biggest stall in every comms test (39-74%); next target: cache synth output.
T4 airflow re-run: 48x128 measured 14.3x at M16 (predicted 11.96x, verified), knee then flat (M48 15.3x);
fit fails only when extrapolated past swept M -> rec M now capped at the largest measured M.
Skid buffer (user's Doppler wheelbase design, examples/gysim_skid_stalls.py, results/skid_research_cpu.json):
horizon ceil((L-1)*2^16/step) exact on 2048/2048 lags for L = 4, 8, 16, 32; every signal matches a
Python reference; two DUT mutants caught. 60-word burst at 50% lag: no buffer 119 cycles, L4 114,
L8 106, L16 90, L32 60. Streaming throughput 0.745 for all L (buffer delays the stall, no throughput).
Stall finder CPU: sim 60%, baseline sim 35%, checker 5%; already batched, no gain (verified).
Skid test now covers the user's retimed design too (registered NCO carry: horizon = formula + 1):
exact on 2048/2048 lags for both designs at L = 4..32 (results/skid_research_cpu.json). Retimed is
~1 cycle faster on 60-word bursts (e.g. 50% lag L8: 105 vs 106). Reference model now runs on a fixed
4096-lane sample (horizon + scoreboard still checked on every lane); records move to CPU per chunk
and designs are checked one at a time (the 64K-lane T4 sweep had run out of GPU memory).
User's gysim_doppler_wheelbase_fusion.py: passes (bp 71), but its runner is not gysim (one torch op
per gate, 1024 identical lanes, no data check): 0.04 M vs gysim 0.29 M lane-cycles/s on CPU.
T4 skid re-run (03a33bd, results/stalls_skid_t4_summary.md): no OOM; horizon exact 4096/4096 for both
designs at L = 4..32. 4K lanes: checker 48%, already batched (verified). 64K lanes: sim 47%, checker
2.87 s -> 2.08 s (38% -> 24%); batching withheld (work-bound GPU). Next lever if wanted: all-lane checks on GPU.
