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

## Colab T4 scaling-workload sweep
Tests whether the wheelbase gain grows when wakeups grow. (a) context 8K/16K/32K at
rho=0.5 (4/8/16 hops); (b) rho 0.25/0.5/1.0 at 16K. Clones wheelbase-lab if the
token can, else asks to upload `tools/tune_wheelbase.py` + `tools/workloads.py`.

```python
# ── Wheelbase scaling-workload sweep (T4) ──
from google.colab import userdata, files
import os, sys, subprocess, json, glob, statistics as st
TOKEN = userdata.get("GITHUB_TOKEN")
os.chdir("/content")
for repo in ("coma-kv", "wheelbase-lab"):
    os.system(f"rm -rf {repo}")
    os.system(f"git clone -q https://{TOKEN}@github.com/sttbalan-bit/{repo}.git")
assert os.path.isdir("/content/coma-kv"), "coma-kv clone failed"
if os.path.isdir("/content/wheelbase-lab/tools"):
    TOOLS = "/content/wheelbase-lab/tools"
else:
    print("wheelbase-lab not cloneable with this token -> upload tune_wheelbase.py AND workloads.py")
    os.makedirs("/content/tools", exist_ok=True); os.chdir("/content/tools"); files.upload(); os.chdir("/content")
    TOOLS = "/content/tools"
assert os.path.exists(f"{TOOLS}/workloads.py"), "workloads.py missing"
os.system("nvidia-smi -L")

GRID = ["--emas", "0.05", "0.15", "--prefetch", "1", "2", "--skid-caps", "2", "8"]
def run(ctx, rho, tag):
    out = f"/content/results/scaling_{tag}.json"
    r = subprocess.run([sys.executable, f"{TOOLS}/tune_wheelbase.py", "--device", "cuda",
        "--coma-kv", "/content/coma-kv", "--workload", "scaling", "--rho", str(rho),
        "--ctx", str(ctx), "--layers", "28", "--steps", "128", "--budgets", "1.5", *GRID,
        "--out", out], capture_output=True, text=True)
    print(f"--- {tag} (ctx={ctx}, rho={rho}) rc={r.returncode}"); print(r.stdout[-600:] or r.stderr[-1500:])

for ctx in (8192, 16384, 32768): run(ctx, 0.5, f"ctx{ctx}_rho0.5")      # (a) context sweep
for rho in (0.25, 1.0):          run(16384, rho, f"ctx16384_rho{rho}")   # (b) density sweep

print("\n==== scaling summary ====")
print(f"{'tag':>20} | hops | events off/on | gate | mean eta_off | mean gain | best gain | best stall/")
for f in sorted(glob.glob("/content/results/scaling_*.json")):
    d = json.load(open(f)); R = d["runs"]; h = R[0]["hops"]
    eo, en = R[0]["events_off"], R[0]["events_on"]
    gate = "PASS" if (eo >= 1.5 * h and en <= 1.25 * h) else "FAIL"
    fin = [r["stall_reduction_x"] for r in R if r["stall_reduction_x"] != float("inf")]
    print(f"{os.path.basename(f)[8:-5]:>20} | {h:>4} | {eo:>5}/{en:<5} | {gate} | "
          f"{st.mean(r['eta_off'] for r in R):>12.1f} | {st.mean(r['eta_gain_x'] for r in R):>8.3f}x | "
          f"{max(r['eta_gain_x'] for r in R):>8.3f}x | {max(fin) if fin else 'inf':>10}")
```

## CPU real-model grid with arm C (local)
Same grid as `results/real_ab_cpu.json` (2K/4K × salience 0.05/0.10/0.20 × 3 repeats),
plus arm C. A and B are re-run in the same session as controls; the fp16 arm is
skipped (`--no-ref`) because C does not change it. Run alone: no other CPU jobs.
```
python -u tools/real_ab.py --self-check           # ~1 min: A/B/C at 512 ctx
python -u tools/real_ab.py --no-ref --out results/real_ab_cpu_c.json
```
`-u` makes the per-cell lines show up in the log as they finish.

## Passkey A/B with arm C (CPU local, T4 Colab)
One unpredictable attention jump; per-phase metrics and gates (design in
`real-model-ab.md`). Grid: depth 0.1/0.5/0.9 × salience 0.05/0.10 × 3 repeats.
```
python -u tools/real_ab.py --workload passkey --self-check        # ~1 min
python -u tools/real_ab.py --workload passkey --ctx 2048 4096 --salience 0.05 0.10 --out results/passkey_cpu.json
```
Each passkey cell prints a second line: key blocks + tiers, cold cut per phase for B
and C, key recall in A, answer NLL per arm, onset stall, gates.

T4 cell (4K/8K/16K, one run per ctx so a 16K OOM keeps the rest):
```python
# ── Wheelbase passkey A/B with arm C (T4) ──
from google.colab import userdata, files
import os, sys, subprocess, json, glob
TOKEN = userdata.get("GITHUB_TOKEN")
os.chdir("/content")
for repo in ("coma-kv", "wheelbase-lab"):
    os.system(f"rm -rf {repo}")
    os.system(f"git clone -q https://{TOKEN}@github.com/sttbalan-bit/{repo}.git")
assert os.path.exists("/content/coma-kv/musique_ans_v1.0_dev.jsonl"), "coma-kv clone failed"
if os.path.isdir("/content/wheelbase-lab/tools"):
    TOOLS = "/content/wheelbase-lab/tools"
else:
    print("wheelbase-lab not cloneable with this token -> upload tools/real_ab.py AND tools/predictors.py")
    os.makedirs("/content/tools", exist_ok=True); os.chdir("/content/tools"); files.upload(); os.chdir("/content")
    TOOLS = "/content/tools"
assert all(os.path.exists(f"{TOOLS}/{n}") for n in ("real_ab.py", "predictors.py")), "upload both files"
assert "recall-at" in open(f"{TOOLS}/real_ab.py").read(), "old real_ab.py: needs the passkey build"
os.system('pip -q install "transformers>=4.56"')
os.system("nvidia-smi -L")

for ctx in (4096, 8192, 16384):
    out = f"/content/results/passkey_t4_ctx{ctx}.json"
    r = subprocess.run([sys.executable, f"{TOOLS}/real_ab.py", "--device", "cuda",
        "--coma-kv", "/content/coma-kv", "--workload", "passkey", "--ctx", str(ctx),
        "--depth", "0.1", "0.5", "0.9", "--salience", "0.05", "0.10", "--out", out],
        capture_output=True, text=True)
    print(f"--- ctx={ctx} rc={r.returncode}"); print(r.stdout[-3000:] if r.returncode == 0 else r.stderr[-2500:])

PH = ("drift", "onset", "answer", "after")
print("\n==== passkey T4 summary ====")
print(f"{'ctx':>6} {'dep':>4} {'sal':>5} | key tiers | A cold/step by phase | B cut% by phase     | "
      f"C cut% by phase     | key rec A | ans NLL A/B/C/R      | stall A/B/C ms | B/A    C/A    | gates")
rows = []
for f in glob.glob("/content/results/passkey_t4_ctx*.json"):
    rows += json.load(open(f))["cells"]
for c in sorted(rows, key=lambda c: (c["ctx"], c["passkey"]["depth"], c["salience"])):
    p, ar = c["passkey"], c["arms"]
    ph = {n: x["phases"] for n, x in ar.items()}
    cut = p["phase_cold_cut_pct"]
    ref = (p["fp16_phases"] or {}).get("answer", {}).get("nll", "-")
    fmt = lambda d: "/".join("-" if d.get(k) is None else f"{d[k]:g}" for k in PH)
    print(f"{c['ctx']:>6} {p['depth']:>4} {c['salience']:>5} | {str(p['key_tiers_A']):>9} | "
          f"{'/'.join(str(ph['A_off'][k]['cold_per_step']) for k in PH):>20} | {fmt(cut['B_on']):>19} | "
          f"{fmt(cut.get('C_margin', {})):>19} | {ph['A_off']['answer']['key_recall']:>9} | "
          f"{ph['A_off']['answer']['nll']}/{ph['B_on']['answer']['nll']}/{ph.get('C_margin', {}).get('answer', {}).get('nll', '-')}/{ref} | "
          f"{'/'.join(str(v) for v in p['onset_stall_ms'].values()):>14} | "
          f"{c['b_vs_a_speedup_x']}x {c.get('c_vs_a_speedup_x', '-')}x | "
          f"{'OK' if p['gates_ok'] else {k: v for k, v in p['gates'].items() if v is False}}")
```
Read it as: phases are drift / onset (the question) / answer (key digits) / after.
Prediction: C cut > B cut in drift; both ≈ 0 at onset; answer NLL equal across A/B/C.
Rows whose gates are not OK are not evidence.

## Colab T4 real-model A/B (`real_ab.py`)
Qwen2.5-0.5B, wheelbase off (A) vs on (B) vs plain fp16 (R), salience 0.05/0.10/0.20,
3 repeats. 2K/4K match the CPU grid (hardware comparison); 8K/16K test longer
context. One run per context, so a crash at 16K keeps the others. Needs the
MuSiQue file, which is in coma-kv. Arm C = margin next-block predictor
(`tools/predictors.py`). Upload fallback: `tools/real_ab.py` AND `tools/predictors.py`.

```python
# ── Wheelbase real-model A/B (T4) ──
from google.colab import userdata, files
import os, sys, subprocess, json, glob
TOKEN = userdata.get("GITHUB_TOKEN")
os.chdir("/content")
for repo in ("coma-kv", "wheelbase-lab"):
    os.system(f"rm -rf {repo}")
    os.system(f"git clone -q https://{TOKEN}@github.com/sttbalan-bit/{repo}.git")
assert os.path.exists("/content/coma-kv/musique_ans_v1.0_dev.jsonl"), "coma-kv clone failed"
if os.path.isdir("/content/wheelbase-lab/tools"):
    TOOLS = "/content/wheelbase-lab/tools"
else:
    print("wheelbase-lab not cloneable with this token -> upload tools/real_ab.py AND tools/predictors.py")
    os.makedirs("/content/tools", exist_ok=True); os.chdir("/content/tools"); files.upload(); os.chdir("/content")
    TOOLS = "/content/tools"
assert all(os.path.exists(f"{TOOLS}/{n}") for n in ("real_ab.py", "predictors.py")), "upload both files"
os.system('pip -q install "transformers>=4.56"')   # real_ab passes dtype=, needs a recent transformers
os.system("nvidia-smi -L")

for ctx in (2048, 4096, 8192, 16384):
    out = f"/content/results/real_ab_t4_ctx{ctx}.json"
    r = subprocess.run([sys.executable, f"{TOOLS}/real_ab.py", "--device", "cuda",
        "--coma-kv", "/content/coma-kv", "--ctx", str(ctx), "--out", out],
        capture_output=True, text=True)
    print(f"--- ctx={ctx} rc={r.returncode}"); print(r.stdout[-1500:] if r.returncode == 0 else r.stderr[-2500:])

print("\n==== real_ab T4 summary ====")
print(f"{'ctx':>6} {'sal':>5} | {'A ms':>7} {'B ms':>7} {'C ms':>7} {'fp16':>7} | wake% | cold/st | "
      f"B cold-% | C cold-% | B/A    | C/A    | NLL A/B/C/R | verdict B / C")
for f in sorted(glob.glob("/content/results/real_ab_t4_ctx*.json"), key=lambda p: int(p.split("ctx")[-1][:-5])):
    for c in json.load(open(f))["cells"]:
        A, B, R = c["arms"]["A_off"], c["arms"]["B_on"], c["ref_fp16"] or {}
        C = c["arms"].get("C_margin", {})
        print(f"{c['ctx']:>6} {c['salience']:>5} | {A['ms_median']:>7} {B['ms_median']:>7} {C.get('ms_median','-'):>7} "
              f"{R.get('ms_median','-'):>7} | {A['wakeup_rate_pct']:>5} | {A['cold_per_step']:>7} | "
              f"{c['cold_reduction_pct']!s:>8} | {c.get('c_cold_reduction_pct','-')!s:>8} | "
              f"{c['b_vs_a_speedup_x']:>5}x | {c.get('c_vs_a_speedup_x','-')!s:>5}x | "
              f"{A['nll']}/{B['nll']}/{C.get('nll','-')}/{R.get('nll','-')} | {c['verdict']} / {c.get('verdict_c','-')}")
```
Paste the summary block back; the per-ctx JSONs can be downloaded with
`files.download(...)` if the full repeats are wanted.

## Colab T4 arm-C margin sweep
How many near-miss blocks should the margin predictor stage per step? Sweeps
`--margin` 1/2/4/8 (skid capacity 8) and 16 (skid capacity 16) at 4K and 16K,
salience 0.05/0.10. Each run re-measures A and B as same-session controls (B changes
with skid capacity; noted in the table). fp16 skipped. Run after the main T4 cell, or
alone: it clones and checks the same things.

```python
# ── Wheelbase arm-C margin sweep (T4) ──
from google.colab import userdata, files
import os, sys, subprocess, json, glob
TOKEN = userdata.get("GITHUB_TOKEN")
os.chdir("/content")
for repo in ("coma-kv", "wheelbase-lab"):
    os.system(f"rm -rf {repo}")
    os.system(f"git clone -q https://{TOKEN}@github.com/sttbalan-bit/{repo}.git")
assert os.path.exists("/content/coma-kv/musique_ans_v1.0_dev.jsonl"), "coma-kv clone failed"
if os.path.isdir("/content/wheelbase-lab/tools"):
    TOOLS = "/content/wheelbase-lab/tools"
else:
    print("wheelbase-lab not cloneable with this token -> upload tools/real_ab.py AND tools/predictors.py")
    os.makedirs("/content/tools", exist_ok=True); os.chdir("/content/tools"); files.upload(); os.chdir("/content")
    TOOLS = "/content/tools"
assert all(os.path.exists(f"{TOOLS}/{n}") for n in ("real_ab.py", "predictors.py")), "upload both files"
os.system('pip -q install "transformers>=4.56"')
os.system("nvidia-smi -L")

SWEEP = [(1, 8), (2, 8), (4, 8), (8, 8), (16, 16)]          # (margin, skid capacity)
for margin, cap in SWEEP:
    out = f"/content/results/margin_t4_m{margin}_cap{cap}.json"
    r = subprocess.run([sys.executable, f"{TOOLS}/real_ab.py", "--device", "cuda",
        "--coma-kv", "/content/coma-kv", "--ctx", "4096", "16384", "--salience", "0.05", "0.10",
        "--margin", str(margin), "--skid-cap", str(cap), "--no-ref", "--out", out],
        capture_output=True, text=True)
    print(f"--- margin={margin} cap={cap} rc={r.returncode}")
    print(r.stdout[-1200:] if r.returncode == 0 else r.stderr[-2500:])

print("\n==== arm-C margin sweep (T4) ====")
print(f"{'ctx':>6} {'sal':>5} {'m':>3} {'cap':>4} | {'A ms':>7} {'B ms':>7} {'C ms':>7} | cold/st A | "
      f"B cold-% | C cold-% | C hits | B/A    | C/A    | NLL A/C         | verdict C")
rows = []
for f in glob.glob("/content/results/margin_t4_m*_cap*.json"):
    d = json.load(open(f)); m, cap = d["config"]["margin"], d["config"]["skid_cap"]
    rows += [(c["ctx"], c["salience"], m, cap, c) for c in d["cells"]]
for ctx, sal, m, cap, c in sorted(rows, key=lambda r: r[:4]):
    A, B, C = c["arms"]["A_off"], c["arms"]["B_on"], c["arms"]["C_margin"]
    print(f"{ctx:>6} {sal:>5} {m:>3} {cap:>4} | {A['ms_median']:>7} {B['ms_median']:>7} {C['ms_median']:>7} | "
          f"{A['cold_per_step']:>9} | {c['cold_reduction_pct']!s:>8} | {c['c_cold_reduction_pct']!s:>8} | "
          f"{C['skid_hits']:>6} | {c['b_vs_a_speedup_x']:>5}x | {c['c_vs_a_speedup_x']:>5}x | "
          f"{A['nll']}/{C['nll']} | {c['verdict_c']}")
```
Paste the summary block back. The best margin is the one with the highest C/A at a
non-tie verdict; if every row ties, the cold-% column still shows which margin
predicts best.

## Git
- Commit/push only when asked. Message style: `Area: what changed`.

## Colab T4: gysim cycles-per-launch sweep (does batching speed up GPU tests?)
```python
# ── gysim M sweep (T4) ──
from google.colab import userdata
import os, subprocess, sys
T = userdata.get("GITHUB_TOKEN"); os.chdir("/content")
for r in ("gpu-yosys-sim", "wheelbase-lab"):
    os.system(f"rm -rf {r}; git clone -q https://{T}@github.com/sttbalan-bit/{r}.git")
os.system("pip -q install -e /content/gpu-yosys-sim yowasp-yosys")
os.system("nvidia-smi -L")
print(subprocess.run([sys.executable, "/content/wheelbase-lab/tools/gysim_checks.py", "--only-c",
      "--device", "cuda", "--out", "results/gysim_m_sweep_t4.json"], capture_output=True, text=True).stdout[-1500:])
```
If wheelbase-lab won't clone with the token, upload `tools/gysim_checks.py` to /content and
run it from there. Read: `n_rec_cycles` = launch cost in cycles; if it is large (>> 1),
batching (bigger M) speeds GPU tests by about (1 + n_rec)/(1 + n_rec/M).

## Colab T4: stall finder on gysim crc32 (where does the test time go?)
```python
# ── stall finder: gysim crc32 (T4) ──
from google.colab import userdata
import os, subprocess, sys
T = userdata.get("GITHUB_TOKEN"); os.chdir("/content")
for r in ("gpu-yosys-sim", "wheelbase-lab"):
    os.system(f"rm -rf {r}; git clone -q https://{T}@github.com/sttbalan-bit/{r}.git")
os.system("pip -q install -e /content/gpu-yosys-sim -e /content/wheelbase-lab yowasp-yosys")
os.system("nvidia-smi -L")
for lanes in (4096, 262144):
    out = f"results/stalls_crc32_t4_{lanes}.json"
    subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", "examples/gysim_crc32_stalls.py",
        "--repeats", "5", "--sweep-m", "1", "4", "16", "--holdout", "65", "--loop", "sim", "--out", out,
        "--", "--lanes", str(lanes), "--device", "cuda"], cwd="/content/wheelbase-lab")
    print(open(f"/content/wheelbase-lab/{out[:-5]}.md").read())
```
Expected on T4 (`results/crc32_breakdown_t4.json`): 4096 lanes loop "verified", N_rec ~4.8 (rec M ~44),
current M 65 vs rec M ~44: expect "already batched at M=65 (>= recommended M), no gain" (or a small gain if current M is lower). CPU run: `results/stalls_crc32_cpu.md`.
Local: `E:\gpu-yosys-sim\.venv\Scripts\python.exe -m wheelbase.stallfinder run examples/gysim_crc32_stalls.py ...`
(venv has `pip install -e E:\wheelbase-lab --no-deps`; set `YOWASP_CACHE_DIR=D:\re-suite\cache\YoWASP`).
Real-model: `python tools/real_ab.py --self-check --stalls` also writes `<out>_stalls.json`.

## Colab T4: stall finder on gysim communication blocks (Hamming, scrambler, FIR)
Needs the `stall-finder` branch on GitHub (the cell clones it with `-b stall-finder`).
```python
# ── stall finder: gysim comms blocks (T4) ──
from google.colab import userdata
import os, subprocess, sys
T = userdata.get("GITHUB_TOKEN"); os.chdir("/content")
os.system(f"rm -rf gpu-yosys-sim; git clone -q https://{T}@github.com/sttbalan-bit/gpu-yosys-sim.git")
os.system(f"rm -rf wheelbase-lab; git clone -q -b stall-finder https://{T}@github.com/sttbalan-bit/wheelbase-lab.git")
os.system("pip -q install -e /content/gpu-yosys-sim -e /content/wheelbase-lab yowasp-yosys")
os.system("nvidia-smi -L")
for block in ("hamming", "scrambler", "fir"):
    for lanes in (4096, 65536):
        out = f"results/stalls_{block}_t4_{lanes}.json"
        subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", f"examples/gysim_{block}_stalls.py",
            "--repeats", "5", "--sweep-m", "1", "4", "16", "--holdout", "65", "--loop", "sim", "--out", out,
            "--", "--lanes", str(lanes), "--device", "cuda"], cwd="/content/wheelbase-lab")
        print(f"===== {block} {lanes} lanes"); print(open(f"/content/wheelbase-lab/{out[:-5]}.md").read())
```
Paste back the six printed reports. CPU runs: `results/stalls_{hamming,scrambler,fir}_cpu.md`.

## Colab T4: stall finder on the airflow test (2D lattice-Boltzmann, NACA 0012)
```python
# ── stall finder: airflow LBM (T4) ──
from google.colab import userdata
import os, subprocess, sys
T = userdata.get("GITHUB_TOKEN"); os.chdir("/content")
os.system(f"rm -rf wheelbase-lab; git clone -q -b stall-finder https://{T}@github.com/sttbalan-bit/wheelbase-lab.git")
os.system("pip -q install -e /content/wheelbase-lab"); os.system("nvidia-smi -L")
W = "/content/wheelbase-lab"
print(subprocess.run([sys.executable, "examples/aero_lbm_stalls.py", "--self-check", "--device", "cuda"],
                     cwd=W, capture_output=True, text=True).stdout[-800:])
for H, Wd in ((48, 128), (192, 512)):
    out = f"results/stalls_aero_t4_{H}x{Wd}.json"
    subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", "examples/aero_lbm_stalls.py",
        "--repeats", "5", "--sweep-m", "1", "2", "16", "--holdout", "4", "--loop", "solve", "--out", out,
        "--", "--H", str(H), "--W", str(Wd), "--device", "cuda"], cwd=W)
    print(f"===== grid {H}x{Wd}"); print(open(f"{W}/{out[:-5]}.md").read())
```
Paste back the self-check line and both reports. Batching = M angle cases per tensor; current M = 1.

## Colab T4: Doppler wheelbase skid buffer in gysim, original + retimed (horizon sweep + stall finder)
```python
# ── skid buffer (T4) ──
from google.colab import userdata
import os, subprocess, sys
T = userdata.get("GITHUB_TOKEN"); os.chdir("/content")
os.system(f"rm -rf gpu-yosys-sim; git clone -q https://{T}@github.com/sttbalan-bit/gpu-yosys-sim.git")
os.system(f"rm -rf wheelbase-lab; git clone -q -b stall-finder https://{T}@github.com/sttbalan-bit/wheelbase-lab.git")
os.system("pip -q install -e /content/gpu-yosys-sim -e /content/wheelbase-lab yowasp-yosys")
W = "/content/wheelbase-lab"
# 8192 lanes = 4096 lags per design and depth; 3122 cycles each (64K lanes ran out of GPU memory)
r = subprocess.run([sys.executable, "examples/gysim_skid_stalls.py", "--lanes", "8192", "--designs", "orig", "retimed",
                    "--depths", "2", "3", "4", "5", "--device", "cuda", "--out", "results/skid_research_t4.json"],
                   cwd=W, capture_output=True, text=True)
print("===== horizon sweep 8K lanes (exact lanes / lanes)"); print(r.stdout[-1500:] or r.stderr[-1500:])
for lanes in (4096, 65536):
    out = f"results/stalls_skid_t4_{lanes}.json"
    subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", "examples/gysim_skid_stalls.py",
        "--repeats", "5", "--sweep-m", "1", "4", "16", "--holdout", "65", "--loop", "sim", "--out", out,
        "--", "--lanes", str(lanes), "--device", "cuda"], cwd=W)
    print(f"===== stall finder {lanes} lanes"); print(open(f"{W}/{out[:-5]}.md").read())
```
