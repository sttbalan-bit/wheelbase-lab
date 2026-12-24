"""Self-check verifying stage shares, N_rec fit, holdout accuracy, first-call trap, and overhead."""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any

from .core import _spin, session
from .report import summarize
from .runner import run

_TOY_SCRIPT = """\
import wheelbase.stallfinder as sf
from wheelbase.stallfinder.core import _spin

_FIRST = True

def main(argv):
    global _FIRST
    with sf.session("selfcheck_toy") as s:
        with s.stage("setup"):
            _spin(0.030 if _FIRST else 0.002)
            _FIRST = False
        with s.loop("sim", cycles=64, m=64) as lp:
            _spin(64 * 50e-6 + (64 / lp.m) * 200e-6)
        s.output(42)
"""


def selfcheck() -> dict[str, Any]:
    """Run all 4 spec §7 verification checks on CPU and return pass/fail dict."""
    # 1. Known spin stages 60 / 30 / 10 ms -> shares within 5 percentage points
    with session("selfcheck_shares") as s:
        with s.stage("s60"):
            _spin(0.060)
        with s.stage("s30"):
            _spin(0.030)
        with s.stage("s10"):
            _spin(0.010)
    rep = summarize([s.result()])
    shares_ok = (
        abs(rep["stages"]["s60"]["share_pct"] - 60.0) <= 5.0
        and abs(rep["stages"]["s30"]["share_pct"] - 30.0) <= 5.0
        and abs(rep["stages"]["s10"]["share_pct"] - 10.0) <= 5.0
    )

    # 2 & 3. Toy loop (N_rec = 4.0) + first-call trap (30 ms cold vs 2 ms warm)
    with tempfile.TemporaryDirectory(prefix="wheelbase_sf_selfcheck_") as tmp:
        toy_path = os.path.join(tmp, "toy.py")
        with open(toy_path, "w", encoding="utf-8") as fh:
            fh.write(_TOY_SCRIPT)
        r = run(
            toy_path,
            [],
            repeats=3,
            sweep_m=[1, 4, 16],
            holdout=64,
            loop="sim",
        )

    lp = r["loops"]["sim"]
    st_setup = r["stages"]["setup"]
    fit_ok = abs(lp["n_rec"] - 4.0) / 4.0 <= 0.10
    holdout_ok = lp["holdout_err_pct"] is not None and abs(lp["holdout_err_pct"]) <= 5.0
    trap_ok = (
        st_setup["one_time_s"] is not None
        and abs(st_setup["one_time_s"] - 0.028) <= 0.008
        and st_setup["warm_median_s"] < 0.005
        and lp["status"] == "verified"
    )

    # 4. Overhead: 10,000 empty stages -> < 20 us/stage on CPU
    n_empty = 10_000
    with session("selfcheck_overhead") as s_ov:
        t0 = time.perf_counter()
        for _ in range(n_empty):
            with s_ov.stage("empty"):
                pass
        elapsed = time.perf_counter() - t0
    overhead_us = (elapsed / n_empty) * 1e6
    overhead_ok = overhead_us < 20.0

    return {
        "shares_ok": bool(shares_ok),
        "fit_ok": bool(fit_ok),
        "holdout_ok": bool(holdout_ok),
        "trap_ok": bool(trap_ok),
        "overhead_ok": bool(overhead_ok),
        "overhead_us": round(overhead_us, 2),
    }
