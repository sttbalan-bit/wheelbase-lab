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

## CPU grid A/B (2026-12-13) — `results/real_ab_cpu.json`
Qwen2.5-0.5B fp32 on CPU, 4 threads, MuSiQue, 128 teacher-forced steps (8 warmup), 3 repeats.

| ctx | sal | sel/blocks | A ms (±) | B ms (±) | fp16 ms | wake % | cold/step A→B | cold cut | B/A | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 2K | 0.05 | 7/127 | 160.7 (0.5) | 164.2 (5.0) | 156.0 | 97.6 | 1.54→1.32 | 14.3% | 0.978× | tie |
| 2K | 0.10 | 13/127 | 168.6 (3.7) | 174.5 (6.9) | 156.0 | 100 | 2.35→2.10 | 10.6% | 0.966× | tie |
| 2K | 0.20 | 26/127 | 169.8 (1.6) | 171.1 (0.5) | 156.0 | 100 | 2.54→2.25 | 11.4% | 0.993× | tie |
| 4K | 0.05 | 13/255 | 169.2 (4.6) | 173.6 (6.2) | 174.8 | 100 | 2.50→2.27 | 9.2% | 0.975× | tie |
| 4K | 0.10 | 26/255 | 178.8 (2.9) | 178.4 (1.6) | 174.8 | 100 | 3.62→3.43 | 5.2% | 1.002× | tie |
| 4K | 0.20 | 51/255 | 181.4 (1.0) | 182.3 (0.8) | 174.8 | 100 | 3.52→3.29 | 6.5% | 0.995× | tie |

- **Shipped rule: no speed-up anywhere** (0.966–1.002×, all ties). Its cold cut is small
  and *shrinks with context* (10–14% at 2K, 5–9% at 4K), and staging costs about what it saves.
- **Wakeups are universal:** 98–100% of steps wake cold blocks, 1.5–3.6 per step.
  More context means more cold wakeups per step.
- **Quality:** A and B NLL are identical in every cell (prefetch never changes what attention
  sees, as it should). Tiered NLL is within ~0.03 of fp16.
- **Side result:** at 4K / sal 0.05, sparse tiered decode (169 ms) is already slightly
  faster than dense fp16 (175 ms); at 2K it is slower. Sparse attention starts to pay off
  between 2K and 4K on this CPU.
- Takeaway: on a real model the shipped prefetch rule is the weak link, which is why arm C exists.

## Oracle ceiling (2026-12-13) — `results/oracle_cpu.json`, `real_ab.py --oracle`
Arm O decompresses every block into the arena before timing (`prewarm`), so no step can
wake a cold block; selection, gather and attention are the same as A. **A/O = the most
any prefetcher can ever save.** O woke 0 blocks in every cell (gate passed).

| ctx | sal | A ms (±) | O ms (±) | fp16 ms | ceiling A/O | saved ms/token |
|---|---|---|---|---|---|---|
| 2K | 0.05 | 161.7 (2.5) | 154.2 (1.2) | 157.0 | 1.049× (tie) | 7.5 |
| 2K | 0.10 | 171.6 (7.3) | 155.7 (3.8) | 157.0 | 1.102× | 15.8 |
| 2K | 0.20 | 182.4 (15.5) | 160.8 (2.7) | 157.0 | 1.134× | 21.6 |
| 4K | 0.05 | 169.9 (2.5) | 156.0 (0.9) | 175.6 | 1.089× | 13.9 |
| 4K | 0.10 | 177.2 (1.6) | 161.4 (2.2) | 175.6 | 1.098× | 15.8 |
| 4K | 0.20 | 181.3 (0.9) | 170.7 (6.2) | 175.6 | 1.062× | 10.6 |

- **Ceiling 1.05–1.13×.** My earlier estimate from the A-vs-fp16 gap (≤ ~3%) was wrong:
  sparse attention savings were hiding part of the wakeup cost.
- **Why every prefetch arm tied:** the gain ≈ ceiling × share of wakeups avoided, minus
  staging cost. C avoided ~37% → ~3–4% gross, under the 5% bar. B (~11%) → ~1%.
  To clear 5% a predictor needs most wakeups avoided at near-zero staging cost.
- **Side result:** with wakeups removed, tiered sparse decode beats dense fp16 at 4K
  (156–171 vs 176 ms).

**Arm C partial grid (stopped after 3 of 6 cells, 2026-12-13; log only):**
2K / sal 0.05 / 0.10 / 0.20: C avoided 33.1 / 36.6 / 37.0% of cold wakeups (B 14.3 / 10.6
/ 11.4%); C/A 0.926 / 1.032 / 1.039×, B/A 0.984 / 1.018 / 1.026×; all ties.

**Decision (2026-12-13):** prefetch-rule work on CPU stops here (passkey grid and margin
sweep not run). The wheelbase is being redesigned as a measuring tool: stall share +
oracle ceiling, and the N_rec / eta formula tested where a knob changes M (gysim).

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

## Passkey A/B with arm C (designed + built 2026-12-13 in `real_ab.py --workload passkey`)
Build notes: the onset phase is the whole question ("\nWhat is the pass key? The pass key
is", ~10 steps), not only the first 3 tokens. The answer phase is the 5 steps that predict
" 71829". Per-step logs for repeat 0 are stored per arm. The text builder was checked
with the tokenizer (key lands in the logged blocks; answer span decodes to " 71829").
Caveat: at depth 0.9 the key can overlap the HOT tail (e.g. 4K / sal 0.10: key blocks
227–229, HOT = 229–254). `key_tiers_A` and the onset-cold gate show this per cell.
Real-model self-check pending (CPU busy with the arm-C grid).
**Question.** MuSiQue decode drifts slowly, which is the case the margin predictor
bets on. Passkey forces one *unpredictable jump*: the query suddenly needs a block
buried deep in COLD. Does any prefetch rule help there, and does C keep its edge
after the jump? This marks where the stall-hiding theory stops: a prefetcher can only
hide stalls it can see coming.

**Workload (change to `build_text_ids`).** Today the recall sentence is the *last*
~15 tokens of the continuation, so the jump happens at the very end and there are no
after-jump steps to measure. Instead put it at a fixed continuation offset
(`--recall-at`, default 48 of 128 steps) and let filler text continue after it:
`prompt = body[:cut] + KEY + body[cut:]`, `cont = filler[:48] + RECALL + filler[...]`.
The key sits at `--depth` of the prompt, so it is never in the HOT tail (HOT = last
blocks), and it lands in WARM or COLD. Log the key's block ids (from its token span /
16, after the 16-token sink).

**Phases** (every per-step metric is reported per phase, not only as a whole):
| Phase | Steps | Expectation |
|---|---|---|
| drift | warmup .. recall-1 | like MuSiQue: C cuts cold wakeups more than B |
| onset | first 3 recall tokens | no arm can predict it → cold-cut ≈ 0 for B and C |
| answer | tokens of "71829" | key block must be selected; did it come from skid or cold? |
| after | rest | C should re-converge fastest (its near-misses follow the new query) |

**New measurements.**
- Per-step log saved to JSON (ms, cold count, skid hits, selected ids for layer 0 and
  the last layer). Needed for phases; also lets later analysis re-cut without re-running.
- **Key-block recall:** share of answer steps where any key block is in the selection,
  per layer. This measures *selection*, not prefetch: if it is low, the tiered cache
  cannot find the key at all and the speed numbers are moot.
- **Answer NLL** (mean NLL on the "71829" tokens) per arm vs fp16. This is the quality check
  for the jump; whole-continuation NLL hides it.
- **Onset stall:** ms of the first 3 recall steps minus the drift median.

**Arms.** R fp16, A off, B shipped rule, C margin (best margin from the T4 sweep; 4 until
then). Optional C+: margin plus the key block's similarity neighbours once it is first
hit, to test whether "follow the jump" beats "follow the drift".

**Grid.** depth 0.1 / 0.5 / 0.9 × salience 0.05 / 0.10 × 3 repeats. CPU: 2K, 4K.
T4: 4K, 8K, 16K.

**Validity gates** (a failed cell is reported, not counted):
1. fp16 answer NLL is low (model can do passkey at this length at all).
2. A has cold wakeups in the onset phase (the jump really hit a cold block).
3. Key-block recall in A ≥ 50% of answer steps (selection finds the key; else it is a
   selection failure, not a prefetch result).

**Falsifiable predictions.** (1) Drift phase: C cold-cut > B cold-cut, as on MuSiQue.
(2) Onset: B and C cold-cut both within noise of 0. If either is clearly above 0, the
jump was more predictable than assumed. (3) After phase: C needs fewer steps than B to
get back to its drift cold rate. (4) Answer NLL: A, B and C equal within noise, since
prefetch should not change what attention sees. A gap means a bug.

**Build steps.** `--recall-at` in `build_text_ids`; return key block ids and phase
boundaries; per-step selection capture (wrap `_select_active_blocks` on the instance);
phase metrics + gates in the cell dict; `--self-check` covers passkey at 512 ctx.
Colab cell = the main T4 cell with `--workload passkey --depth ...`.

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
