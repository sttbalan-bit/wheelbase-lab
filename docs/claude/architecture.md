# Architecture: the wheelbase idea and how to adapt it

## The core idea
A **wheelbase** is an adaptive controller around a repeated unit of work (a decode
step, a sim tick, a build task, a request):

1. **Baseline** — track the steady-state cost of the cheap/common path (e.g. EMA of
   per-step time on the hot path).
2. **Budget** — allow a *recovery budget* for disruptive/expensive events, expressed
   relative to the baseline (e.g. `max_rec_token_equiv = 1.5` baseline-steps).
3. **Adapt** — schedule the expensive work (prefetch, stage, batch, defer) so it is
   hidden under the budget instead of stalling the hot path.

It is **not** a passive profiler: the measurement is the feedback signal that drives
the scheduling, which is why it can make a run *faster*, not slower.

## Origin (COMA-KV)
`ComaKVWheelbaseProfiler` (`coma-kv/engine/profiler.py`): `start_step()` /
`end_step(decode_step, cold_blocks_resuscitated, rs_ecc_corrected)` / `summary()`.
Metrics: `decode_efficiency_eta_pct` (throughput efficiency) and
`worst_pickup_n_rec_tokens` (worst-case stall when a COLD INT2 block is woken). The
"ON" arm adds a 1–2 block entity-linked WARM-INT4 skid-buffer prefetch that stages
the next-needed blocks before attention asks for them.

## Adapting to a new test (the research program)
Keep the three parts; change their clothes. Candidate adaptations:

| Test type       | Baseline            | Expensive event        | Wheelbase action            |
|-----------------|---------------------|------------------------|-----------------------------|
| LLM decode      | hot-tier TPOT (EMA) | waking a cold block    | prefetch next block (skid)  |
| Gym / sim loop  | steady tick time    | env reset / rare branch| pre-stage next episode state|
| Build / CI      | median task time    | heavy task (dex/R8)    | schedule so it doesn't serialize|
| Request loop    | p50 latency         | cold cache / retry     | warm ahead, budget retries  |

For each: define the baseline estimator, the budget relative to it, and the
pre-staging action — then prove it with the A/B (`tools/wheelbase_ab.py`).

## The A/B metric contract
A result JSON is `{"contexts": {<ctx>: {<off_mode>: {...}, <on_mode>: {...}}}}`.
Each mode exposes an **efficiency** key (higher = faster) and a **stall** key
(lower = better). Defaults match COMA-KV; override via the analyzer's flags so the
same analysis fits a different test's output.
