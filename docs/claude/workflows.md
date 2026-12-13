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

## Colab T4 tuning sweep (the "harder" run)
Clones **both** repos (harness here, engine in coma-kv), sweeps 3 contexts ×
ema×prefetch×skid at 28 layers / 128 steps, then prints best-per-context + trend.
Needs a `GITHUB_TOKEN` Colab secret with read access to both private repos.
Expect ~10–20 min on a T4 (trim `--skid-caps` or drop 32768 to shorten).

```python
# ── Wheelbase T4 tuning sweep ──
from google.colab import userdata
import os, sys, subprocess, json, glob
TOKEN = userdata.get("GITHUB_TOKEN")
os.chdir("/content")
for repo in ("coma-kv", "wheelbase-lab"):
    os.system(f"rm -rf {repo}")
    os.system(f"git clone -q https://{TOKEN}@github.com/sttbalan-bit/{repo}.git")
os.system("nvidia-smi -L")
os.chdir("/content/wheelbase-lab")

for CTX in (8192, 16384, 32768):
    print(f"\n===== ctx={CTX} =====")
    subprocess.run([sys.executable, "tools/tune_wheelbase.py",
        "--device", "cuda", "--coma-kv", "/content/coma-kv",
        "--ctx", str(CTX), "--layers", "28", "--steps", "128",
        "--budgets", "1.5", "--emas", "0.05", "0.15", "0.3",
        "--prefetch", "1", "2", "--skid-caps", "2", "4", "8",
        "--out", f"results/tune_wheelbase_t4_ctx{CTX}.json"], check=True)

# ── aggregate: best per context + does gain grow with context? ──
print("\n==== T4 tuning summary ====")
print(f"{'ctx':>7} | {'best eta x':>10} | {'@ ema/pf/cap':>14} | {'best stall/':>11}")
for f in sorted(glob.glob('results/tune_wheelbase_t4_ctx*.json'), key=lambda p: int(''.join(filter(str.isdigit, p.split('ctx')[-1])))):
    d = json.load(open(f)); runs = d['runs']; ctx = d['config']['ctx']
    be = max(runs, key=lambda r: r['eta_gain_x'] or 0)
    fin = [r for r in runs if r['stall_reduction_x'] != float('inf')]
    bs = max(fin or runs, key=lambda r: r['stall_reduction_x'] if r['stall_reduction_x'] != float('inf') else 0)
    print(f"{ctx:>7} | {be['eta_gain_x']:>9}x | {be['ema_alpha']}/{be['prefetch_blocks']}/{be['skid_capacity']:>3} | {bs['stall_reduction_x']:>10}x")
print("\nResults: results/tune_wheelbase_t4_ctx*.json (on the Colab VM).")

# ── optional: push results back to the repo ──
# subprocess.run("git add results && git -c user.email=sttbalan@gmail.com -c user.name=sttbalan "
#   "commit -m 'Add T4 tuning sweep results' && "
#   f"git push https://{TOKEN}@github.com/sttbalan-bit/wheelbase-lab.git main", shell=True)
```

## Git
- Commit/push only when asked. Message style: `Area: what changed`.
