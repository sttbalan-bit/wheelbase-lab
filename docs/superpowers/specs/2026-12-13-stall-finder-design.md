# Whole-test stall finder — design (2026-12-13)

## Intent
Before anyone optimizes a test, show where its time goes and which change would actually
alter it. The crc32_fuzz run on T4 proved the need: the loop we tuned was 3.5% of the test;
synthesis (78 s), JIT (6 s), setup (94% of a warm run) and the checker (59% at 262k lanes)
were the real stalls. The wheelbase formula is kept, but applied only to stages that run in
repeated launches, and only as a prediction that is checked.

## Goals
1. Exact per-stage time for any Python test (CPU or CUDA), with shares of the whole.
2. Cold vs warm split: one-time costs (synth, JIT, cache fill) separated from per-run costs.
3. Name the biggest stall and the upper bound of fixing each stage (Amdahl).
4. For loop stages: fit N_rec, recommend M, predict the whole-test gain, and **verify the
   prediction on a held-out M** before reporting it as a recommendation.
5. Same tool in gysim, COMA-KV and wheelbase-lab; results as JSON + a short Markdown table.

## Non-goals
- No automatic stage discovery (that is approach B). Stages are named by the test author.
- No optimizing: it recommends and predicts, it never changes the test.
- No sub-millisecond kernel profiling (use torch.profiler for that).

## Anti-goals (would make it a failure even if it runs)
- Reporting a gain that was not checked against a measurement.
- Hiding order or warm-up effects (the crc32 confound must be impossible by construction).
- Timer overhead or GPU async skew large enough to change a stage's ranking.
- More than ~3 lines of change to adopt in an existing test.

## Constraints
- Python 3.10+, stdlib + torch only (torch optional; CPU path must work without it).
- Windows + Colab. Keep C: clean (no caches written; outputs under the caller's results/).
- Local CPU only; GPU numbers come from Colab cells.

## Approaches considered
- **A. Stage timer added to tests (chosen).** Exact boundaries, GPU-synced, cheap, has the
  controlled M the formula needs. Cost: a few lines per test.
- B. Hands-off profiler grouping by module: no edits, but guessed boundaries and misattributed
  async GPU time. Rejected.
- C. Black-box A/B runner: no edits, but many runs and cannot split stages. Rejected; its one
  good idea (fresh processes for cold runs) is folded into A's runner.

## Design

### 1. API (module `wheelbase/stallfinder.py`)
```python
import wheelbase.stallfinder as sf

with sf.session("crc32_fuzz", device="cuda") as s:      # one test run
    with s.stage("synth"):   prog = compile_netlist(...)
    with s.stage("setup"):   sim = PackedSim(prog, L, "cuda")
    with s.loop("sim", cycles=65, m=65) as lp:            # a launch-driven stage
        for c0 in range(0, 65, lp.m): sim.run(chunk(c0, lp.m))
    with s.stage("checker"): check(out)
```
- `stage(name)`: wall time, nested stages allowed (`synth/yosys`); parent time excludes
  nothing (children are shown as a breakdown, shares computed per level).
- `loop(name, cycles, m)`: a stage whose body is driven in launches of `lp.m` cycles. The
  runner may override `m` (see 3). The body must read `lp.m`, not a hard-coded value.
- GPU: on CUDA the session calls `torch.cuda.synchronize()` at every stage enter/exit, so
  queued work is charged to the stage that issued it. Sync points are counted and reported.
- `sf.mark(name)` for a zero-length event (e.g. "first token").

### 2. Measurement rules (what makes it trustworthy)
- **Timer overhead calibrated** per session (empty stages timed 200x); reported, and a stage
  smaller than 10x the overhead is flagged "below resolution".
- **Repeats:** a session can be run N times (default 5); per stage report median and spread
  (max-min). Rankings use medians; a stage whose spread overlaps the next stage's median is
  marked "tied".
- **Cold vs warm by construction:** the runner (3) does run 1 in a **fresh process** (cold) and
  runs 2..N in one warm process; never compares a cold arm with a warm one. One-time cost of a
  stage = cold - warm median.
- **Order control:** when comparing M values, order is alternated and each M gets the same
  number of warm repeats.
- **Coverage check:** sum of top-level stages vs session wall time; the gap is reported as
  "unstaged" and flagged if > 10%.

### 3. Runner (`python -m wheelbase.stallfinder run <script> [args] --repeats 5 [--sweep-m 1 4 16 --holdout 65]`)
- Runs the script's sessions: 1 cold fresh process + N-1 warm repeats (script exposes
  `def main(sf_session)` or uses `sf.session` itself; runner sets an env var with the plan).
- `--sweep-m`: for each loop stage, warm runs at each M (alternating), fit
  time/cycle = c + s/M by least squares, N_rec = s/c.
- `--holdout`: measure one more M not used in the fit; report prediction error. Without a
  held-out check, recommendations are printed as "unverified".

### 4. Report (JSON + Markdown)
Per stage: cold, warm median, spread, share of warm total, one-time cost, sync count, flags.
Whole test: warm total, cold total, unstaged gap, timer overhead.
Ranking: stages by warm share, plus a "fix ceiling" per stage = total / (total - stage) (the
whole-test speed-up if that stage cost zero).
Loop stages: c, s, N_rec, fit residual, held-out error, recommended M (smallest M reaching
90% of the M→∞ gain, ≈ 9·N_rec), predicted whole-test gain = Amdahl over the loop stage.
Verdict line: "Biggest stall: <stage> (<share>%, ceiling <x>x)." and, if a loop stage exists,
"Batching <stage>: predicted <x>x whole-test, held-out error <e>% (verified|unverified)."

### 5. Validity gates (a report fails loudly, not silently)
- held-out error > 15% → loop recommendation withheld, formula marked "does not fit here".
- unstaged gap > 10% → "add stages" warning.
- any stage below resolution in the top 3 → ranking marked provisional.
- results differ between M values (caller passes an `equal=` check) → batching marked unsafe.

### 6. Integrations
- **pytest plugin** (`-p wheelbase.stallfinder.pytest`): a `stalls` fixture = session; writes one
  report per test to `results/stalls/<test>.json` and a summary table at the end.
- **gysim:** wrap `examples/crc32_fuzz.py` and `bench/run_overhead.py` first (re-does the crc32
  breakdown with the confound removed).
- **COMA-KV:** wrap `real_ab.py` decode (stages: prefill, fill, decode-loop, nll).
- **Colab:** one cell template that runs the runner with `--device cuda` and prints the table.

### 7. Self-tests (`--self-check`, no GPU needed)
- Synthetic test with known stage costs (sleeps) → shares within 5%.
- Synthetic loop with known c and s → fitted N_rec within 10%, held-out within 5%.
- Order-confound trap: a stage that is slow only on first call → must show as one-time cost,
  not as an M effect.
- Overhead: 10k empty stages → per-stage overhead reported, < 20 µs on CPU.

## What is left to the builder
File layout inside `wheelbase/`, JSON field names, Markdown styling, how the runner passes
the plan (env var vs argument), CLI flag spelling, and test fixtures — all builder's call,
as long as sections 2 and 5 hold.

## Calls I made (for review)
- Default 5 repeats, cold run always in a fresh process.
- 15% held-out bar (same as the evidence plan), 10% unstaged bar, 90%-of-gain rule for M.
- Lives in wheelbase-lab as a small package; gysim/COMA-KV import it, nothing copied in.
- GPU sync at every stage boundary (accuracy over a little overhead; sync count reported).
