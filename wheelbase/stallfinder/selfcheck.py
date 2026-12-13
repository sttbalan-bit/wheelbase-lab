"""Self-check: prove the tool recovers known answers (spec section 7)."""
import time
from pathlib import Path

from . import _toy
from .core import session
from .runner import run

_TOY = str(Path(_toy.__file__))


def selfcheck() -> dict:
    sh = run(_TOY, ["shares"], repeats=5)["stages"]
    shares_ok = all(abs(sh[n]["share_pct"] - w) <= 5 for n, w in (("a", 60), ("b", 30), ("c", 10)))

    r = run(_TOY, [], repeats=3, sweep_m=[1, 4, 16], holdout=64, loop="sim")
    lp = r["loops"]["sim"]
    fit_ok = lp["n_rec"] is not None and abs(lp["n_rec"] / 4.0 - 1) <= 0.10
    holdout_ok = lp["holdout_err_pct"] is not None and abs(lp["holdout_err_pct"]) <= 5
    st = r["stages"]["setup"]
    trap_ok = st["one_time_s"] > 0.015 and st["warm_median_s"] < 0.01 and lp["status"] == "verified"

    n = 10_000
    with session("overhead") as s:
        t = time.perf_counter()
        for _ in range(n):
            with s.stage("e"):
                pass
        us = (time.perf_counter() - t) / n * 1e6
    return {"shares_ok": shares_ok, "fit_ok": fit_ok, "holdout_ok": holdout_ok,
            "trap_ok": trap_ok, "overhead_ok": us < 20, "overhead_us": us}
