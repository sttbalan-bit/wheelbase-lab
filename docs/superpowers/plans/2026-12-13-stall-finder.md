# Whole-Test Stall Finder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A stage timer that any Python test adds in ~3 lines, which reports per-stage time (cold vs warm), the biggest stall, and — for launch-driven loop stages — a wheelbase-formula batching prediction that is verified on a held-out M before it is shown.

**Architecture:** Package `wheelbase/stallfinder/` in wheelbase-lab: `core` (sessions, stages, loops, GPU sync, overhead), `fit` (pure maths: launch-cost fit, M recommendation, Amdahl), `report` (stats over repeats, ranking, gates, JSON/Markdown), `runner` + `_worker` (cold fresh process, warm repeats, M sweep), `selfcheck`, `pytest_plugin`. Results are plain dicts; files under the caller's `results/`.

**Tech Stack:** Python ≥3.10, stdlib; torch optional (CUDA sync only); pytest for tests and the plugin.

**Spec:** `docs/superpowers/specs/2026-12-13-stall-finder-design.md`

## Global Constraints
- Python 3.10+, stdlib + torch only; torch optional — the CPU path must import and run without torch.
- Windows + Colab. Keep C: clean (no caches written; outputs under the caller's `results/`).
- Adoption: ≤ ~3 lines changed in an existing test.
- Defaults (from spec): 5 repeats; cold run = fresh process; held-out bar 15%; unstaged bar 10%; below-resolution = stage < 10× timer overhead; overhead target < 20 µs/stage on CPU.
- Recommended M = smallest integer M ≥ 1 with M/(M+N_rec) ≥ 0.9, i.e. `max(1, ceil(9*N_rec))` (90% of M→∞ throughput; pinned here, the spec's "≈ 9·N_rec").
- Never report an unverified batching gain as a recommendation (label it "unverified").
- Local test command: `python -m pytest -q tests/stallfinder` from `E:\wheelbase-lab` (global Python 3.13 has pytest 9.1 + torch CPU).

## Review Focus
1. Exception raised inside a stage → that stage's time is still recorded, the exception propagates, and the session result has `"failed": true`. (Task 1 test.)
2. Loop body that ignores `lp.m` (hard-coded chunking) → sweep is flat; fit gives N_rec ≤ ~0 → report flags "loop does not respond to m", no recommendation. (Task 2 + Task 4 tests.)
3. Same stage entered many times in one session (stage inside a Python loop) → times accumulate and `count` is reported. (Task 1 test.)
4. `device="cuda"` without torch/CUDA → clear `RuntimeError` at `session()` entry; `device="cpu"` works with torch absent. (Task 1 test.)
5. Script given to the runner has no `main(argv)` → runner exits non-zero with a one-line message naming the script. (Task 5 test.)

---

### Task 1: Core timer (session, stage, loop handle, marks, sync, overhead)

**Files:**
- Create: `pyproject.toml` (package `wheelbase`, no deps, `[tool.pytest.ini_options] pythonpath = ["."]`)
- Create: `wheelbase/__init__.py` (empty), `wheelbase/stallfinder/__init__.py`, `wheelbase/stallfinder/core.py`
- Test: `tests/stallfinder/test_core.py`

**Interfaces:**
- Produces (exported from `wheelbase.stallfinder`):
  - `session(name: str, device: str = "cpu", sync: Callable[[], None] | None = None) -> Session` (context manager). On exit, if env `WHEELBASE_SF_OUT` is set, appends `json.dumps(result)` + `"\n"` to that path.
  - `Session.stage(name: str)` context manager; nested names joined with `/` (`"synth/yosys"`).
  - `Session.loop(name: str, cycles: int, m: int) -> Loop` context manager; `Loop.m: int` = `m` unless env `WHEELBASE_SF_PLAN` (JSON `{"loop_m": {name: int}}`) overrides it.
  - `Session.mark(name: str) -> None`; `Session.output(value) -> None` stores a sha256 hex digest (tensor → `value.detach().cpu().numpy().tobytes()`, else `repr(value).encode()`).
  - `Session.result() -> dict` with keys: `name, device, wall_s, failed, overhead_s, sync_count, stages: {path: {"seconds": float, "count": int}}, loops: {name: {"cycles": int, "m": int, "seconds": float}}, marks: {name: float_offset_s}, output_digest: str | None`.
  - `_spin(seconds: float) -> None` (perf_counter busy-wait; used by tests and selfcheck).

- [ ] **Step 1: Write failing tests**
```python
def test_stage_times_and_nesting():
    with sf.session("t") as s:
        with s.stage("a"):
            _spin(0.02)
            with s.stage("b"): _spin(0.01)
    r = s.result()
    assert abs(r["stages"]["a"]["seconds"] - 0.03) < 0.005
    assert abs(r["stages"]["a/b"]["seconds"] - 0.01) < 0.003
    assert r["failed"] is False and r["wall_s"] >= 0.03

def test_repeated_stage_accumulates():
    with sf.session("t") as s:
        for _ in range(5):
            with s.stage("x"): _spin(0.002)
    assert s.result()["stages"]["x"]["count"] == 5

def test_exception_recorded_and_propagates():
    with pytest.raises(ValueError):
        with sf.session("t") as s:
            with s.stage("boom"): _spin(0.005); raise ValueError
    r = s.result(); assert r["failed"] and r["stages"]["boom"]["seconds"] > 0.004

def test_sync_called_at_every_boundary():
    calls = []
    with sf.session("t", device="cuda", sync=lambda: calls.append(1)) as s:
        with s.stage("a"): pass
    assert s.result()["sync_count"] == len(calls) >= 2

def test_cuda_without_torch_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError):
        with sf.session("t", device="cuda"): pass

def test_plan_overrides_loop_m(monkeypatch):
    monkeypatch.setenv("WHEELBASE_SF_PLAN", '{"loop_m": {"sim": 16}}')
    with sf.session("t") as s:
        with s.loop("sim", cycles=64, m=64) as lp: assert lp.m == 16
    assert s.result()["loops"]["sim"] == {"cycles": 64, "m": 16, "seconds": pytest.approx(0, abs=0.01)}

def test_overhead_measured_and_small():
    with sf.session("t") as s: pass
    assert 0 < s.result()["overhead_s"] < 20e-6

def test_output_digest_stable():
    a, b = sf.session("a"), sf.session("b")
    with a as s1: s1.output([1, 2])
    with b as s2: s2.output([1, 2])
    assert s1.result()["output_digest"] == s2.result()["output_digest"]
```
- [ ] **Step 2: Run, expect FAIL** — `python -m pytest -q tests/stallfinder/test_core.py` → ImportError.
- [ ] **Step 3: Implement `core.py`.** `overhead_s` = median of 200 empty enter/exit pairs measured at session entry (excluded from `wall_s`). With `device="cuda"` and no `sync` given, use `torch.cuda.synchronize`; raise `RuntimeError("stallfinder: device='cuda' needs torch with CUDA")` if unavailable. Loop also counts as a stage named `name` (so it appears in `stages`).
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `git add pyproject.toml wheelbase tests/stallfinder/test_core.py && git commit -m "stallfinder: core session/stage/loop timer"`

### Task 2: Fit maths (launch cost, M recommendation, Amdahl)

**Files:** Create `wheelbase/stallfinder/fit.py`; Test `tests/stallfinder/test_fit.py`

**Interfaces:**
- Produces:
  - `fit_launch_cost(per_cycle_s: dict[int, float]) -> dict` → `{"c": float, "s": float, "n_rec": float, "residual_pct": float, "responds_to_m": bool}`; least squares of `y = c + s/M`; needs ≥ 2 distinct M else `ValueError`; `responds_to_m = n_rec > 0.05`.
  - `predict_per_cycle(c: float, s: float, m: int) -> float` = `c + s/m`.
  - `recommend_m(n_rec: float) -> int` = `max(1, ceil(9 * n_rec))`.
  - `fix_ceiling(total: float, stage: float) -> float` = `total / (total - stage)` (`inf` if equal).
  - `amdahl(total: float, stage_old: float, stage_new: float) -> float` = `total / (total - stage_old + stage_new)`.

- [ ] **Step 1: Write failing tests**
```python
def test_fit_recovers_known_c_s():
    pts = {m: 100e-6 + 450e-6 / m for m in (1, 2, 8, 64)}
    f = fit_launch_cost(pts)
    assert f["c"] == pytest.approx(100e-6, rel=1e-6) and f["n_rec"] == pytest.approx(4.5, rel=1e-6)
    assert f["responds_to_m"]

def test_flat_sweep_does_not_respond():
    assert not fit_launch_cost({1: 1e-3, 4: 1e-3, 16: 1e-3})["responds_to_m"]

def test_fit_needs_two_m():
    with pytest.raises(ValueError): fit_launch_cost({4: 1e-3})

def test_recommend_m():
    assert recommend_m(4.52) == 41 and recommend_m(0.0) == 1 and recommend_m(0.22) == 2

def test_ceilings():
    assert fix_ceiling(10, 9) == pytest.approx(10) and amdahl(10, 4, 1) == pytest.approx(10 / 7)
```
- [ ] **Step 2: Run, expect FAIL.**  **Step 3: Implement.**  **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `git commit -m "stallfinder: launch-cost fit, M recommendation, Amdahl"`

### Task 3: Report (repeats, cold/warm, ranking, gates, JSON + Markdown)

**Files:** Create `wheelbase/stallfinder/report.py`; Test `tests/stallfinder/test_report.py`

**Interfaces:**
- Consumes: `Session.result()` dicts (Task 1); `fit_launch_cost`, `recommend_m`, `fix_ceiling`, `amdahl` (Task 2).
- Produces:
  - `summarize(warm: list[dict], cold: dict | None = None, sweep: dict | None = None) -> dict`. `sweep` = `{loop_name: {"per_cycle_s": {m: s}, "holdout_m": int | None, "holdout_s": float | None, "digests": {m: str}}}`.
    Output keys: `stages: {path: {"cold_s", "warm_median_s", "spread_s", "share_pct", "one_time_s", "count", "flags": [..]}}`, `total: {"warm_s", "cold_s", "unstaged_pct", "overhead_s"}`, `ranking: [path...]` (top-level only, by warm median), `ties: [[a, b]...]`, `loops: {name: {fit fields, "recommended_m", "holdout_err_pct", "pred_whole_x", "status": "verified"|"unverified"|"withheld"|"unsafe"|"no-response"}}`, `warnings: [str]`, `verdict: [str]`.
  - `to_markdown(summary: dict) -> str`.
- Rules (exact): share over top-level warm medians; flag `"below-resolution"` if warm median < 10 × overhead; tie if `|median_a - median_b| <= max(spread_a, spread_b)` for neighbours in the ranking; warning if `unstaged_pct > 10`; ranking marked provisional (warning) if any of top 3 is below resolution; loop status: `"unsafe"` if digests differ across M, else `"no-response"` if not `responds_to_m`, else `"withheld"` if `holdout_err_pct > 15`, else `"verified"` if a holdout exists, else `"unverified"`; `pred_whole_x` = `amdahl(warm_total, loop_s_at_current_m, cycles * predict_per_cycle(c, s, recommended_m))`.

- [ ] **Step 1: Write failing tests** (build result dicts by hand, no timing):
```python
def test_shares_ranking_ties_and_unstaged(): ...  # stages a=6s,b=3s,c=1s, wall 11s
    # assert ranking == ["a","b","c"]; share a == 60.0; unstaged_pct == pytest.approx(9.09, 0.01); no unstaged warning
def test_one_time_cost_from_cold(): ...  # cold synth 80s, warm 2s -> one_time_s == 78
def test_loop_status_rules():  # verified / withheld (err 20%) / unsafe (digest differs) / no-response (flat)
    ...
def test_markdown_has_verdict():
    assert "Biggest stall: a" in to_markdown(summarize(warm_runs))
```
  (Implementer writes the dict fixtures; the assertions above are the required ones, with values exactly as commented.)
- [ ] **Step 2: Run, expect FAIL.**  **Step 3: Implement.**  **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `git commit -m "stallfinder: summary, gates, markdown report"`

### Task 4: Runner + worker (cold fresh process, warm repeats, M sweep with alternation, holdout)

**Files:** Create `wheelbase/stallfinder/runner.py`, `wheelbase/stallfinder/_worker.py`, `wheelbase/stallfinder/__main__.py`; Test `tests/stallfinder/test_runner.py`, fixture script `tests/stallfinder/fixtures/toy_test.py`

**Interfaces:**
- Consumes: Task 1 env contract (`WHEELBASE_SF_OUT`, `WHEELBASE_SF_PLAN`), Task 3 `summarize`, `to_markdown`.
- Produces:
  - Script contract: the target defines `main(argv: list[str]) -> None` and opens `sf.session(...)` inside it.
  - `python -m wheelbase.stallfinder._worker <script> --times N [-- args]`: imports the script once (runpy, `run_name="__sf__"`), calls `main(args)` N times.
  - `run(script: str, args: list[str], repeats: int = 5, sweep_m: list[int] | None = None, holdout: int | None = None, loop: str | None = None, python: str = sys.executable, out: str | None = None) -> dict` — returns the `summarize` dict; writes JSON to `out` and Markdown next to it (`.md`).
    Order: (1) cold = worker `--times 1` in a fresh subprocess; (2) warm = one worker `--times repeats-1`; (3) if `sweep_m`: one warm worker per round, rounds alternate M order (`sweep_m`, then reversed, …) until each M has `max(3, repeats-1)` timings; holdout M measured last in the same alternation; `holdout in sweep_m` → `ValueError`.
  - CLI: `python -m wheelbase.stallfinder run <script> [--repeats 5] [--sweep-m 1 4 16] [--holdout 65] [--loop sim] [--out results/x.json] [-- script args]`; prints Markdown.

- [ ] **Step 1: Write failing tests** — `toy_test.py`: stages `setup` (spin 30 ms first call per process, 2 ms after — the order-confound trap) and `loop("sim", cycles=64, m)` spinning `64*50e-6 + (64/m)*200e-6`, then `s.output(42)`.
```python
def test_cold_warm_split_catches_first_call_trap(tmp_path):
    r = run(TOY, [], repeats=3, out=str(tmp_path / "r.json"))
    st = r["stages"]["setup"]
    assert st["one_time_s"] == pytest.approx(0.028, abs=0.006) and st["warm_median_s"] < 0.004

def test_sweep_fits_and_verifies(tmp_path):
    r = run(TOY, [], repeats=3, sweep_m=[1, 4, 16], holdout=64, loop="sim", out=str(tmp_path / "r.json"))
    lp = r["loops"]["sim"]
    assert lp["n_rec"] == pytest.approx(4.0, rel=0.10) and lp["status"] == "verified"
    assert abs(lp["holdout_err_pct"]) < 5

def test_holdout_in_sweep_rejected():
    with pytest.raises(ValueError): run(TOY, [], sweep_m=[1, 4], holdout=4, loop="sim")

def test_script_without_main_fails_clearly(tmp_path):
    bad = tmp_path / "bad.py"; bad.write_text("x = 1\n")
    p = subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", str(bad)], capture_output=True, text=True)
    assert p.returncode != 0 and "bad.py" in p.stderr and "main(argv)" in p.stderr
```
- [ ] **Step 2: Run, expect FAIL.**  **Step 3: Implement.**  **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** — `git commit -m "stallfinder: runner with cold/warm split and verified M sweep"`

### Task 5: Self-check command (spec §7)

**Files:** Create `wheelbase/stallfinder/selfcheck.py`; Modify `__main__.py` (`selfcheck` subcommand); Test `tests/stallfinder/test_selfcheck.py`

**Interfaces:** Consumes Tasks 1–4. Produces `selfcheck() -> dict` with `{"shares_ok", "fit_ok", "holdout_ok", "trap_ok", "overhead_ok", "overhead_us"}`; CLI `python -m wheelbase.stallfinder selfcheck` exits 0 only if all true.
- Checks (exact bars): known spin stages 60/30/10 ms → each share within 5 points; toy loop → N_rec within 10%, holdout within 5%; first-call trap → shows as one-time cost, M sweep unaffected (status "verified"); 10,000 empty stages → overhead < 20 µs.

- [ ] **Step 1: Failing test** — `def test_selfcheck_all_pass(): assert all(v for k, v in selfcheck().items() if k.endswith("_ok"))`
- [ ] **Step 2: FAIL.**  **Step 3: Implement (reuse `toy_test.py` via `run`).**  **Step 4: PASS.**
- [ ] **Step 5: Commit** — `git commit -m "stallfinder: selfcheck command"`

### Task 6: pytest plugin

**Files:** Create `wheelbase/stallfinder/pytest_plugin.py`; Test `tests/stallfinder/test_plugin.py` (uses `pytester`)

**Interfaces:** Produces fixture `stalls` (a `Session` named by the test node id, `device` from env `STALLS_DEVICE`, default `"cpu"`); on teardown writes `results/stalls/<nodeid with [/:] -> _>.json` under the rootdir; `pytest_terminal_summary` prints one line per test: `<test>: biggest stall <stage> <share>%`. Enabled with `-p wheelbase.stallfinder.pytest_plugin`.

- [ ] **Step 1: Failing test**
```python
def test_plugin_writes_report(pytester):
    pytester.makepyfile("def test_x(stalls):\n    with stalls.stage('work'): pass\n")
    r = pytester.runpytest("-p", "wheelbase.stallfinder.pytest_plugin")
    r.assert_outcomes(passed=1)
    assert list((pytester.path / "results" / "stalls").glob("*.json"))
    r.stdout.fnmatch_lines(["*biggest stall work*"])
```
- [ ] **Step 2: FAIL.**  **Step 3: Implement** (`pytest_plugins = ["pytester"]` in `tests/stallfinder/conftest.py`).  **Step 4: PASS.**
- [ ] **Step 5: Commit** — `git commit -m "stallfinder: pytest plugin"`

### Task 7: Integrations — gysim crc32 (CPU + Colab), COMA-KV real_ab

**Files:**
- Create: `examples/gysim_crc32_stalls.py` (in wheelbase-lab; gysim itself is not modified)
- Modify: `tools/real_ab.py` (`--stalls` flag: wraps prefill, fill, decode loop, nll in stages; no behaviour change without the flag)
- Modify: `docs/claude/workflows.md` (Colab cell), `docs/claude/status.md`, `CLAUDE.md` routing row for the stall finder

**Interfaces:** Consumes the CLI (Task 4) and `session` (Task 1).
- `gysim_crc32_stalls.py` defines `main(argv)`: args `--lanes`, `--device`; stages `synth`, `setup`, `loop("sim", cycles=65, m=65)` driving `sim.run` in chunks of `lp.m`, `checker`; `s.output(got)`.

- [ ] **Step 1: Install for gysim's venv** — `E:\gpu-yosys-sim\.venv\Scripts\python.exe -m pip install -e E:\wheelbase-lab --no-deps` → `import wheelbase.stallfinder` works in that venv.
- [ ] **Step 2: CPU run** — `E:\gpu-yosys-sim\.venv\Scripts\python.exe -m wheelbase.stallfinder run examples/gysim_crc32_stalls.py --repeats 5 --sweep-m 1 4 16 --holdout 65 --loop sim --out results/stalls_crc32_cpu.json -- --lanes 4096 --device cpu` → Markdown printed; `synth` shows a large `one_time_s`; loop status is "no-response" or "verified" (CPU N_rec ≈ 0.3), never "unsafe".
- [ ] **Step 3: COMA-KV smoke** — `python tools/real_ab.py --self-check --stalls` → still prints its normal line and saves a stalls JSON; without `--stalls`, output identical to before (diff the printed line format).
- [ ] **Step 4: Colab cell** in `workflows.md`: clones gpu-yosys-sim + wheelbase-lab, `pip install -e` both, runs Step 2 with `--device cuda` for 4096 and 262144 lanes, prints both Markdown reports. Expected on T4 (from `results/crc32_breakdown_t4.json`): 4096 lanes loop "verified", N_rec ≈ 4.8, whole-test predicted gain small (sim ≈ 3.5% share).
- [ ] **Step 5: Update docs + commit + push** — `git commit -m "stallfinder: gysim crc32 + real_ab integrations, Colab cell"`; `git push`.
