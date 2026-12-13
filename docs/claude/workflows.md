# Workflows: run an A/B, analyze, save

Open when running anything or producing results.

## Environment
- Windows, PowerShell primary (Git Bash available). Python 3.13, torch CPU-only.
- GPU = Google Colab T4. COMA-KV runs come from the `coma-kv` repo's benchmark; this
  repo analyzes and stores the results.

## Run the COMA-KV wheelbase A/B
In a clone of the `coma-kv` repo (not here — engine lives there):
```
# CPU (local)
python benchmark_wheelbase_4k_32k.py --layers 28 --steps 64 --out results/wheelbase_ab_cpu_28L.json
# GPU (Colab T4 cell): clone coma-kv with GITHUB_TOKEN, then
python -u benchmark_wheelbase_4k_32k.py --device cuda --layers 28 --steps 64 --out results/colab_wheelbase_ab.json
```
The benchmark runs **both arms** itself: `without_prefetch` and
`with_warm_int4_skid_buffer`. Copy the output JSON into this repo's `results/`.

## Analyze (with vs without)
```
python tools/wheelbase_ab.py results/<run>.json
python tools/wheelbase_ab.py --self-test        # sanity-check the math
# other tests: override the schema
python tools/wheelbase_ab.py run.json --off base --on wheelbase --eta-key tps --stall-key p99_ms
```
Prints per-context eta gain + stall reduction + means.

## Results conventions
- New run → `results/<descriptive>.json`. Combined/cross-hardware analysis →
  `results/<name>_analysis.json` (e.g. `wheelbase_ab_cpu_vs_t4.json`).
- Raw Colab JSON lives on the Colab VM until pushed/downloaded — pull it in before
  citing, don't rely on the paste alone.
- Don't overwrite an existing results file without saying so.

## Git
- Commit/push only when asked. Message style: `Area: what changed`.
