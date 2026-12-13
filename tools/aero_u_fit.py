"""Fit the U-shaped airflow batching curve with a 3-term wheelbase formula and test it on held-out M.

time per case t(M) = c * (1 + N_rec/M) + k * M
  c      steady per-case work
  N_rec  launch/recovery cost in units of c (the original wheelbase term)
  k      per-case penalty that grows with batch size (cache / memory pressure)
Best batch M* = sqrt(c*N_rec/k). With k = 0 this is the original formula.

    python tools/aero_u_fit.py --out results/aero_u_fit_cpu.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import aero_lbm_stalls as aero  # noqa: E402


def fit(ms, ts, k_term=True):
    """Least squares for t = a + b/M (+ d*M); returns c, n_rec, k."""
    cols = [[1.0] * len(ms), [1 / m for m in ms]] + ([[float(m) for m in ms]] if k_term else [])
    A = torch.tensor(cols, dtype=torch.float64).T
    sol = torch.linalg.lstsq(A, torch.tensor(ts, dtype=torch.float64)[:, None]).solution[:, 0].tolist()
    a, b, d = sol + [0.0] * (3 - len(sol))
    return {"c": a, "n_rec": b / a, "k": d}


def predict(p, m):
    return p["c"] * (1 + p["n_rec"] / m) + p["k"] * m


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16])
    ap.add_argument("--fit-on", type=int, nargs="+", default=[1, 2, 16])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--H", type=int, default=48)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/aero_u_fit_cpu.json")
    a = ap.parse_args(argv)
    cases = 48  # divisible by every M in the default list
    angles = [-10 + 20 * i / (cases - 1) for i in range(cases)]
    kw = dict(H=a.H, W=a.W, chord=a.W / 4, steps=a.steps, u_in=0.1, tau=0.6, device=a.device)
    sync = torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None)
    aero.solve(angles[:2], **kw)  # warm-up
    times = {m: [] for m in a.ms}
    for r in range(a.rounds):
        for m in (a.ms if r % 2 == 0 else a.ms[::-1]):  # alternate order against drift
            sync(); t0 = time.perf_counter()
            for i in range(0, cases, m):
                aero.solve(angles[i:i + m], **kw)
            sync(); times[m].append((time.perf_counter() - t0) / cases)
    med = {m: statistics.median(v) for m, v in times.items()}
    fm = [m for m in a.fit_on]
    res = {"device": a.device, "grid": [a.H, a.W], "steps": a.steps, "ms_per_case": {m: med[m] * 1e3 for m in a.ms},
           "fit_on": fm}
    for name, kt in (("original", False), ("tweaked", True)):
        p = fit(fm, [med[m] for m in fm], kt)
        held = {m: 100 * (predict(p, m) - med[m]) / med[m] for m in a.ms if m not in fm}
        best = (p["c"] * p["n_rec"] / p["k"]) ** 0.5 if p["k"] > 0 and p["n_rec"] > 0 else float("inf")
        res[name] = {**p, "heldout_err_pct": held, "max_abs_err_pct": max(abs(v) for v in held.values()),
                     "best_m_pred": best}
    true_best = min(med, key=med.get)
    res["best_m_measured"] = true_best
    res["gain_at_best_vs_m1"] = med[1] / med[true_best]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
