# Evidence plan: does the wheelbase formula predict test speed? (2026-12-13)

## The claim, stated so it can fail
For a test driven in launches of M cycles:
  time per cycle = c * (1 + N_rec / M),   N_rec = launch cost / per-cycle work c
So batching speeds a test up by (1 + N_rec) / (1 + N_rec / M), and the gain is large
**only when N_rec is large** (cheap cycles, costly launches). Design side (RTL):
eta = M / (M + N_rec + D), valid when bursts are longer than the pipe.

## Evidence already in hand
| # | Source | What it shows |
|---|---|---|
| E1 | `results/gysim_m_sweep_t4.json` | T4: N_rec = 4.5; batching 5.7x; 3 held-out M predicted within 2.6-4.9% |
| E2 | `results/gysim_checks_cpu.json` (b) | RTL eta with stall term: 0.3 pts mean error (bursts > pipe) |
| E3 | gysim `results/colab_t4_run_overhead{_old,}.json` (commit f287c71) | A past launch-cost fix: crc32@4k 2.5x, rv32i@4k 1.15x, crc32@65k 1.17x, rv32i@65k 1.02x. Gain shrinks as per-cycle work grows, as the formula says. Not yet checked numerically. |
| E4 | CPU sweeps (E1 on CPU) | N_rec = 0.3 -> batching <= 1.3x: the formula also predicts when it won't help |

## Runnable files (candidates), gysim repo
- `bench/*` and the run-overhead cases (crc32, rv32i): already batched via `PackedSim.run`; use for E3.
- Per-cycle Python loops (where batching could still pay): `examples/riscv/closedloop.py`,
  `examples/riscv/fuzz.py`, `examples/riscv/iss.py`, `examples/axi/compare.py`, `bench/bench.py`.
  Read each first: a loop that makes a decision every cycle can't be batched (caps M).

## Steps
1. **E3 check (T4, 1 Colab cell, ~5 min).** M sweep on crc32 and rv32i at 4096 and 65536
   lanes (`gysim_checks.py --only-c`, extended to take a design). Fit N_rec per case. Predict
   each case's old->new gain from the fitted c and the old/new launch costs; compare with E3.
   Pass: all 4 within 10%, and the ranking of gains matches the ranking of N_rec.
2. **Find a real slow test (CPU, read only).** Read the 5 per-cycle scripts; list which loops
   can be batched and to what M, with the reason. Pick the one with the largest predicted gain.
3. **Predict, then change one test (T4).** Write the predicted speed-up down first, batch that
   loop, measure. Pass: within 15% of the prediction, and outputs identical to before.
4. **Falsifiers (any one ends the speed claim):** a case off by > 15%; a big gain where N_rec
   is small; a batched test whose results change.

## After the evidence: route to the design
If steps 1-3 pass, design the "wheelbase planner": two short timing runs give c and N_rec,
it prints the M that reaches 90% of the gain (about 10 x N_rec) and the expected speed-up;
for RTL it gives eta with the stall term and warns when bursts are shorter than the pipe.
The profiler (per-cycle monitor) stays a design-checking tool, not a speed tool.

## Findings from reading gysim (2026-12-13)
- **E3 is explained in gysim's own status (lines ~196-208):** the run() fast path sped up the
  per-cycle *microbenchmark* (CRC 4096 lanes 2.5x ... RV32I 65k 1.02x) but **end-to-end
  examples did not speed up** (CRC 262k 2.05 -> 2.09 s, RV32I fuzz 7.2 -> 7.1 s). Whole runs
  are dominated by one-time Triton JIT + graph capture and by the Python reference model;
  RV32I 65k is memory-bandwidth bound; small designs are bound by kernel count
  (~2 x logic levels per cycle), not Python.
- **The 5 "per-cycle" scripts:** the loops in `closedloop.py` / `fuzz.py` / `iss.py` are the
  Python reference ISS (`ref.step()` per checked lane), not the simulator. Batching cannot
  touch them. `axi/compare.py` already runs the sim in chunks (`run()` per chunk) and steps
  only a Python checker per cycle. `bench/bench.py` is a microbenchmark.
- **So the formula must be applied to the whole test, not one loop:**
    total = fixed (JIT, graph capture, setup) + checker (reference model)
            + cycles x c x (1 + N_rec / M)
  Batching only shrinks the last term. The speed-up of a whole test is capped by the share of
  time in that term (Amdahl), which is why E3's 2.5x never reached the end-to-end runs.

## Revised step 3
Pick one end-to-end test (`examples/crc32_fuzz.py` on T4). Time its three terms separately
(fixed / sim / checker). Predict the whole-test gain from batching = Amdahl over the sim
term, then measure. Pass: within 15%. This is the honest test of "can the theory change
the course of a real test".

## Step 3 result: crc32_fuzz on T4 (2026-12-13) — `results/crc32_breakdown_t4.json`
- **Sim term: formula holds.** Held-out M=65 predicted within 5% (350 vs 369 us; 4086 vs
  4100 us). N_rec = 4.8 at 4096 lanes (batching matters), 0.2 at 262k lanes (it doesn't).
- **Whole test: the sim term is tiny.** 4096 lanes: setup 94% / sim 3.5% / checker 2.8% of
  0.68 s. 262k lanes: setup 29% / sim 12% / checker 59% of 2.24 s. Plus a one-time 78 s
  synthesis and 6 s JIT per fresh run. Batching can change at most ~3-12% of one test and
  ~0.03% of a cold script run.
- **Whole-test ratio check: inconclusive (my cell's fault).** M=65 was timed cold (first,
  graph capture) and M=1 warm (last), so M=1 came out *faster* (0.53x). Order confound, not
  a formula result. Fix if needed: fresh process per arm, alternating order.
- **Conclusion:** the formula correctly says batching won't change the course of this test.
  What would: caching synthesis (78 s), JIT warm-up (6 s), and the checker (59% at 262k).
  That points the design at a whole-test stall finder, not a sim-loop tuner.
