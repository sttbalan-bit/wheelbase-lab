"""Orchestrates cold / warm / sweep runs, each in fresh worker subprocesses."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from .report import summarize, to_markdown

_ROOT = str(Path(__file__).resolve().parents[2])


def _spawn(python, script, args, times, warmup, tmpdir, plan=None):
    """Run one worker; return the session results it appended."""
    fd, path = tempfile.mkstemp(suffix=".jsonl", dir=tmpdir)  # not system TEMP (C:)
    os.close(fd)
    env = dict(os.environ, WHEELBASE_SF_OUT=path,
               PYTHONPATH=os.pathsep.join(filter(None, [_ROOT, os.environ.get("PYTHONPATH")])))
    env.pop("WHEELBASE_SF_PLAN", None)
    if plan:
        env["WHEELBASE_SF_PLAN"] = json.dumps(plan)
    cmd = [python, "-m", "wheelbase.stallfinder._worker", script, "--times", str(times)]
    if warmup:
        cmd.append("--warmup")
    cmd += ["--", *args] if args else []
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr.strip() or f"worker exited {p.returncode}")
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    finally:
        os.unlink(path)


def run(script, args, repeats=5, sweep_m=None, holdout=None, loop=None,
        python=sys.executable, out=None):
    if sweep_m is not None and (len(set(sweep_m)) < 2 or loop is None):
        raise ValueError("sweep_m needs >= 2 distinct values and a loop name")
    if holdout is not None and sweep_m is not None and holdout in sweep_m:
        raise ValueError("holdout must not be one of sweep_m")
    tmp = Path(out).parent if out else Path(_ROOT) / "build" / "stallfinder"
    tmp.mkdir(parents=True, exist_ok=True)
    cold = _spawn(python, script, args, 1, False, tmp)
    if not cold:
        raise ValueError(f"{script}: main() opened no sf.session")
    cold = cold[0]
    warm = _spawn(python, script, args, max(1, repeats - 1), True, tmp)
    sweep = None
    if sweep_m:
        ms = list(dict.fromkeys(sweep_m)) + ([holdout] if holdout is not None else [])
        runs = {m: [] for m in ms}
        for i in range(max(3, repeats - 1)):
            for m in (ms if i % 2 == 0 else ms[::-1]):
                runs[m] += _spawn(python, script, args, 1, True, tmp, {"loop_m": {loop: m}})
        def per_cycle(m):
            for r in runs[m]:
                if loop not in r["loops"]:
                    raise ValueError(f"loop '{loop}' not found; loops seen: {sorted(r['loops'])}")
            return median(r["loops"][loop]["seconds"] / r["loops"][loop]["cycles"] for r in runs[m])
        def digest(m):
            ds = {r["output_digest"] for r in runs[m]}
            return ds.pop() if len(ds) == 1 else f"inconsistent:{m}"  # distinct per M so report sees disagreement
        sm = list(dict.fromkeys(sweep_m))
        sweep = {loop: {"per_cycle_s": {m: per_cycle(m) for m in sm},
                        "holdout_m": holdout,
                        "holdout_s": per_cycle(holdout) if holdout is not None else None,
                        "digests": {m: digest(m) for m in ms}}}
    summary = summarize(warm, cold, sweep)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        Path(out).with_suffix(".md").write_text(to_markdown(summary), encoding="utf-8")
    return summary
