# Design: real-model long-context A/B (wheelbase on vs off)

Status: designed 2026-12-13; probe done; `tools/real_ab.py` built (self-check passes),
CPU grid not yet run. Decides whether the wheelbase is a real
decode accelerator, not just a synthetic one.

## Question
On a real model, in a decode regime where cold blocks actually wake up, does the
wheelbase (skid prefetch on) produce **more tokens per second** than the same cache
with it off — on CPU and on a T4?

## What the code does today (coma-kv, read 2026-12-13)
- `TieredComaCache(full_materialization=False)` = sparse mode: each decode step attends
  to sink + top-k blocks + residual. `k = ceil(salience_ratio × n_blocks)` (default
  0.10), capped at `max_active_blocks`, chosen by cosine similarity of the current key
  to each block's key centroid (`_select_active_blocks`).
- ~75% of blocks start COLD INT2, so most steps probably request cold blocks.
  `last_cold_blocks_resuscitated` reports how many per step.
- Skid ON: `schedule_prefetch(req_blocks[:2])` stages blocks to WARM INT4.
- `benchmark_real.py` feeds that count to `ComaKVWheelbaseProfiler.end_step`.

## Why the earlier real-model result can't be used
`eta=100.0` and `worst N_rec=0.0` exactly. The profiler only learns its baseline on
calm steps. If every step wakes blocks, no baseline is ever set, each step is compared
with itself and the penalty is 0. So eta is **undefined in exactly the regime we care
about**. This A/B therefore uses **wall-clock time** as the main metric and counts
wakeups directly.

## Arms (only the wheelbase differs between A and B)
| Arm | Cache | Purpose |
|---|---|---|
| **A** | tiered, sparse, `use_skid_buffer=False` | wheelbase off |
| **B** | tiered, sparse, `use_skid_buffer=True` | wheelbase on |
| R | plain fp16 `DynamicCache` | absolute speed reference |

Same model, prompt, `salience_ratio`, sink, residual, block size and threads in A and B.
Result: **speedup = A_ms_per_token / B_ms_per_token**. Report R too, since tiered was
slower than fp16 before; a win over A is not automatically a win over plain decoding.

## Inputs
- **Teacher-forced decode for timing:** feed a fixed continuation one token at a time
  (like `benchmark_real.py`'s perplexity path). A and B then process identical tokens,
  so different generated text can't skew the timing.
- **Greedy decode for quality:** answer agreement and gold log-prob vs R. B reads
  prefetched blocks at INT4 instead of INT2, so its outputs may differ slightly from A
  (possibly better). Report, don't require identical.
- **Workloads that make attention jump:** MuSiQue multi-hop docs (in repo) and passkey
  at depths 0.1–0.9. Decode ≥128 tokens so per-step cost dominates.

## Variables
| Variable | CPU (local) | T4 (Colab) |
|---|---|---|
| Model | Qwen2.5-0.5B | 0.5B, then 1.5B |
| Context | 2K, 4K, 8K | 4K, 8K, 16K, 32K |
| `salience_ratio` | 0.05, 0.10, 0.20 | same |
| Prefetch/skid | coma-kv defaults (2) | defaults, plus T4's synthetic best (`prefetch=1, cap=2`) |

`salience_ratio` sets how many blocks each step reads, so it drives how much waking
there is.

## Measurements per arm
- ms/token: drop the first 8 steps (warmup), take the median over steps, repeat 3 times,
  report the median of the 3 runs and the spread.
- **Wakeup rate** = share of steps with `last_cold_blocks_resuscitated > 0`, and the
  mean number of cold blocks per step.
- Skid hit rate (B).
- Prefill time separately (not part of the A/B).

## Validity checks (fail any → that cell is not evidence)
1. Arm A wakeup rate > 0. If 0, nothing was stalling and the cell measured nothing.
2. A and B consumed the same token sequence (teacher-forced, check the length).
3. Timing hygiene: fixed `torch.set_num_threads`, nothing else heavy running (no
   parallel sweeps), CUDA synchronized per step on T4.
4. Spread across the 3 repeats smaller than the A/B difference. Otherwise call it a tie.

## Decision rule
- B faster than A by ≥5% beyond the spread, in cells with high wakeup rate, on a device
  → wheelbase is a real decode accelerator there.
- Tie or B slower → prefetch costs at least what it saves in real decode on that
  device; record where it switches over.
- Prediction (from synthetic): larger effect on T4 than CPU; more effect at higher
  wakeup rate.

## Probe result (2026-12-13, CPU, Qwen2.5-0.5B, 2K ctx, 96 steps, single pass)
`tools/probe_real_wakeups.py` → `results/probe_real_wakeups_cpu_2k.json`.

| Arm | ms/token median | steps waking cold | cold blocks/step | calm steps |
|---|---|---|---|---|
| R fp16 | 157.8 | — | — | — |
| A skid off | 169.1 | 96/96 (100%) | 2.29 | 0 |
| B skid on | 167.1 | 95/96 | 2.05 | 1 |

- **eta=100% was an artifact, confirmed.** Every step wakes cold blocks (13 of 127
  selected, ~2.3 cold), so the profiler never sees a calm step: baseline stays 0.0 and
  eta reads 100%. The profiler's eta is unusable for real sparse decode as built.
- **The prefetch policy is the bottleneck.** Skid ON cuts cold wakeups only ~10%
  (2.29 → 2.05/step). It stages neighbours of the previous step's first 2 blocks, but
  the next blocks are picked by attention similarity, not position, so it mostly
  guesses wrong. A tie on speed is the expected outcome with this policy.
- Speed: B/A 1.012× (single pass, under the 5% bar → tie). fp16 is ~6–7% faster than
  either tiered arm.
- Implication: the real-model A/B tests this prefetch *policy*, not the wheelbase idea.
  A fair test of the idea needs a better predictor of next-step blocks (e.g. stage the
  top-scoring blocks for the *current* query before attention, or reuse last step's
  selection, which overlaps heavily step to step). `real_ab.py` reports
  `cold_reduction_pct` to measure prediction quality directly.

## Margin next-block predictor (built 2026-12-13) — arm C
`tools/predictors.py`, a subclass of `TieredComaCache` (coma-kv not changed).
- **Why the shipped rule misses:** it stages neighbours of the two lowest-id selected
  blocks *in the same step, just before they are read*, so it is not ahead of anything,
  and the neighbours are by key similarity, not by what the next query will pick.
- **Margin rule:** after this step's gather, stage the best-scoring blocks ranked just
  below the top-k that are not already resident (up to `--margin`, default 4, ≤ skid
  capacity). Decode queries drift slowly, so these are the likeliest next entrants.
  Staging uses the arena's async path, so it overlaps the rest of the step. Tier layout
  is identical to A/B; only the prefetch rule differs.
- **Synthetic self-test** (`python tools/predictors.py`, drifting query, 2 layers):
  cold wakeups off 111 / shipped rule 97 (−13%) / margin 74 (−33%); skid hits 38 → 98.
- **Not yet measured on the real model.** `real_ab.py` now runs C by default; the CPU
  grid started before C existed, so it has A/B only.

## Build plan
1. **Probe first (cheap):** one MuSiQue case, 2K, CPU, A only; log per-step cold counts.
   That alone resolves the eta=100% ambiguity. Run it when no other sweep is running.
2. `tools/real_ab.py` in this repo: imports `coma_kv` + `benchmark_real.fill_from` /
   `forward` from the coma-kv clone (no coma-kv edits). Own decode loop with
   per-step telemetry. Writes `results/real_ab_<device>_<model>_<ctx>.json`.
3. CPU grid locally, then a Colab cell for T4 (same pattern as the scaling cell).
4. Summarize in `experiments.md`; update `status.md`.

## Risks
- CPU 0.5B at 8K: prefill is slow; budget ~minutes per cell. Keep the CPU grid small.
- If wakeups happen on every step, the arena may thrash (`max_active_blocks`); log
  arena evictions if exposed.
- The skid prefetch uses only `req_blocks[:2]` of the selected set; that may be a weak
  prefetch policy for real attention. A tie may reflect that policy, not the idea.
