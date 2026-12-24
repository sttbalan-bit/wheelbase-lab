"""Runner coordinating cold fresh-process runs, warm repeats, and alternating M sweeps."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .report import summarize, to_markdown


class RunnerError(RuntimeError):
    """Raised when a worker subprocess fails."""

    def __init__(self, message: str, returncode: int = 1) -> None:
        super().__init__(message)
        self.returncode = returncode


def _invoke_worker(
    python: str,
    script: str,
    args: list[str],
    out_jsonl: str,
    times: int = 1,
    plan_list_path: str | None = None,
) -> list[dict[str, Any]]:
    cmd = [python, "-m", "wheelbase.stallfinder._worker", script]
    if plan_list_path is not None:
        cmd += ["--plan-list", plan_list_path]
    else:
        cmd += ["--times", str(times)]
    if args:
        cmd += ["--", *args]

    env = os.environ.copy()
    env["WHEELBASE_SF_OUT"] = out_jsonl
    env.pop("WHEELBASE_SF_PLAN", None)
    # Ensure wheelbase package is importable in the worker even if not pip-installed yet
    pkg_root = str(Path(__file__).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH", "")
    if pkg_root not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = pkg_root + (os.pathsep + existing_pp if existing_pp else "")

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"worker exited with code {proc.returncode}").strip()
        raise RunnerError(msg, returncode=proc.returncode)

    if not os.path.exists(out_jsonl):
        raise RunnerError(
            f"stallfinder: {script} produced no session results (did main(argv) open sf.session()?)",
            returncode=2,
        )
    records: list[dict[str, Any]] = []
    with open(out_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def run(
    script: str,
    args: list[str] | None = None,
    repeats: int = 5,
    sweep_m: list[int] | None = None,
    holdout: int | None = None,
    loop: str | None = None,
    python: str = sys.executable,
    out: str | None = None,
) -> dict[str, Any]:
    """Run cold + warm repeats and optional alternating M sweep with holdout check."""
    args = list(args or [])
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if sweep_m is not None:
        if holdout is not None and holdout in sweep_m:
            raise ValueError(f"holdout M={holdout} must not appear in sweep_m={sweep_m}")
        if len(set(sweep_m)) < 2:
            raise ValueError("sweep_m requires at least 2 distinct M values")

    with tempfile.TemporaryDirectory(prefix="wheelbase_sf_") as tmp:
        # Run 1 in a fresh process is cold; calls 2..repeats in the same process are warm.
        cold_warm_file = os.path.join(tmp, "cold_warm.jsonl")
        runs = _invoke_worker(python, script, args, cold_warm_file, times=repeats)
        if not runs:
            raise RunnerError(f"stallfinder: {script} recorded zero sessions", returncode=2)

        cold = runs[0]
        warm = runs[1:] if len(runs) > 1 else [runs[0]]

        sweep_data: dict[str, dict[str, Any]] | None = None
        if sweep_m is not None:
            loop_name = loop
            if loop_name is None:
                # Auto-detect the single loop stage if unambiguous
                loop_keys = list(warm[0].get("loops", {}).keys())
                if len(loop_keys) != 1:
                    raise ValueError(
                        f"specify --loop explicitly (found loops: {loop_keys})"
                    )
                loop_name = loop_keys[0]

            all_m = list(sweep_m) + ([holdout] if holdout is not None else [])
            n_rounds = max(3, repeats - 1)

            # Build a single warm worker plan: 1 throwaway warmup call (at sweep_m[0]),
            # followed by alternating forward/reversed rounds over all_m so every M
            # gets equal warm repeats and zero first-call confound.
            plans: list[dict[str, Any]] = [{"loop_m": {loop_name: int(all_m[0])}}]
            scheduled_m: list[int] = []
            for r_idx in range(n_rounds):
                order = all_m if r_idx % 2 == 0 else list(reversed(all_m))
                for m_val in order:
                    plans.append({"loop_m": {loop_name: int(m_val)}})
                    scheduled_m.append(int(m_val))

            plan_path = os.path.join(tmp, "sweep_plans.json")
            with open(plan_path, "w", encoding="utf-8") as fh:
                json.dump(plans, fh)

            sweep_file = os.path.join(tmp, "sweep.jsonl")
            sweep_runs = _invoke_worker(
                python, script, args, sweep_file, plan_list_path=plan_path
            )
            # Drop the warmup call (index 0)
            measured = sweep_runs[1:]
            if len(measured) != len(scheduled_m):
                raise RunnerError(
                    f"expected {len(scheduled_m)} sweep sessions, got {len(measured)}"
                )

            by_m: dict[int, list[float]] = {int(m): [] for m in all_m}
            digests: dict[int, str | None] = {}
            for m_val, rec in zip(scheduled_m, measured):
                lp_info = rec.get("loops", {}).get(loop_name)
                if lp_info is None:
                    raise RunnerError(
                        f"loop '{loop_name}' not recorded in sweep run for M={m_val}"
                    )
                cycles = max(1, int(lp_info["cycles"]))
                by_m[m_val].append(float(lp_info["seconds"]) / cycles)
                if m_val not in digests:
                    digests[m_val] = rec.get("output_digest")

            per_cycle_s = {int(m): float(statistics.median(by_m[int(m)])) for m in sweep_m}
            holdout_s = (
                float(statistics.median(by_m[int(holdout)]))
                if holdout is not None
                else None
            )
            sweep_data = {
                loop_name: {
                    "per_cycle_s": per_cycle_s,
                    "holdout_m": int(holdout) if holdout is not None else None,
                    "holdout_s": holdout_s,
                    "digests": {str(k): v for k, v in digests.items()},
                }
            }

    summary = summarize(warm, cold=cold, sweep=sweep_data)

    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        md_path = out_path.with_suffix(".md")
        md_path.write_text(to_markdown(summary), encoding="utf-8")

    return summary
