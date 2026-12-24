# Wheelbase Lab: project map for Claude

Read this first. Open `docs/claude/*.md` only when the task needs them; don't
re-scan everything to get oriented.

## What this is
Research on the **"wheelbase"** idea: measure a steady-state baseline, bound the
disruptive/expensive work against a *recovery budget* tied to that baseline, and
adapt scheduling so throughput stays high. Observed to **speed up** runs (COMA-KV
decode, gym-sim, Colab T4). Goal: **adapt the core idea to different test types
and prove the speed-up with a with/without A/B each time.**

Origin: `ComaKVWheelbaseProfiler` in the separate `coma-kv` repo. This repo holds
the cross-test method, the A/B analyzer, and the results — not the COMA-KV engine.

## Workflow chart
```
 Task arrives → read this map
   ├── Understand the idea / a new adaptation → docs/claude/architecture.md
   ├── Run an A/B (with vs without) / where results go → docs/claude/workflows.md
   └── Where we are / next test to adapt → docs/claude/status.md
 Run A/B → analyze (tools/wheelbase_ab.py) → save results/<name>.json
         → update status.md if results/plans changed → commit only when asked
```

## Routing table
| If the task is about…                                   | Open                                                     |
|---------------------------------------------------------|----------------------------------------------------------|
| The wheelbase idea, a new test adaptation, the spec     | `docs/claude/architecture.md`                            |
| Running an A/B, the analyzer, results conventions       | `docs/claude/workflows.md`                               |
| Current state, validated runs, next steps, known-bad    | `docs/claude/status.md`                                  |
| Accelerator experiments, evidence, regime, tuning plan  | `docs/claude/experiments.md`                             |
| Real-model long-context A/B design (wall-clock tok/s)   | `docs/claude/real-model-ab.md`                           |
| Evidence plan: formula as a test-speed predictor (gysim) | `docs/claude/evidence-plan.md`                           |
| Whole-test stall finder package, CLI, pytest plugin     | `wheelbase/stallfinder/`, `docs/superpowers/specs/2026-12-13-stall-finder-design.md` |
| The pitch / headline numbers                            | `README.md`                                              |

## Hard rules (always apply)
- **No speed-up claim without a with/without A/B.** Both arms, otherwise identical.
- Headline metrics = efficiency (`eta`) and worst-case stall (`N_rec`)-style numbers.
  `baseline_hot_tpot_ms` is noisy; wall-clock only with warmup + best-of-N.
- **Don't cite `kv_saved_pct`** from COMA-KV tiered runs (known-bad; see coma-kv status).
- Results → `results/<descriptive>.json`; don't overwrite one without saying so.
- COMA-KV engine lives in the `coma-kv` repo; reference it, don't fork it here.
- Platform: Windows, PowerShell primary; local PyTorch CPU-only; GPU = Colab T4.
- Commit/push only when asked.
