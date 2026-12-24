"""Pure-math wheelbase launch-cost fit, M recommendation, and Amdahl ceilings.

Upgrades over naive unweighted OLS on y = c + s/M:
  1. Exact discrete launch rate x(M) = ceil(N / M) / N when total cycles N is known
     (eliminates partial-batch ceiling bias on small/non-divisible N).
  2. Relative-error Weighted Least Squares (w_i = 1 / y_i^2) so high-dynamic-range
     sweeps (e.g. M=1 is 100x slower than M=100) fit both s and c accurately.
  3. Guarded saturation detection: when >= 4 points show a genuine U-turn (large M
     slower than an interior M by > 2%), fits y = c + s*x(M) + b*M and reports the
     exact interior optimum M* = sqrt(s / b).
"""

from __future__ import annotations

import math
from typing import Any


def launch_rate(m: int, cycles: int | None = None) -> float:
    """Exact launches per cycle: ceil(cycles / m) / cycles if cycles given, else 1 / m."""
    if m <= 0:
        raise ValueError(f"m must be positive, got {m}")
    if cycles is not None and cycles > 0:
        return math.ceil(cycles / m) / float(cycles)
    return 1.0 / float(m)


def _solve_2x2_wls(xs: list[float], ys: list[float], ws: list[float]) -> tuple[float, float]:
    """Weighted least squares for y = c + s * x."""
    sw = sum(ws)
    sx = sum(w * x for w, x in zip(ws, xs))
    sy = sum(w * y for w, y in zip(ws, ys))
    sxx = sum(w * x * x for w, x in zip(ws, xs))
    sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    det = sw * sxx - sx * sx
    if abs(det) < 1e-30:
        raise ValueError("fit_launch_cost: degenerate launch rates (all M map to same launch count)")
    c = (sxx * sy - sx * sxy) / det
    s = (sw * sxy - sx * sy) / det
    return c, s


def _solve_3x3_wls(
    xs: list[float], ms: list[float], ys: list[float], ws: list[float]
) -> tuple[float, float, float] | None:
    """Weighted least squares for y = c + s * x + b * m via Gaussian elimination."""
    # Normal equations A @ [c, s, b]^T = rhs
    rows = [[1.0, x, m] for x, m in zip(xs, ms)]
    a = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for r, y, w in zip(rows, ys, ws):
        for i in range(3):
            rhs[i] += w * r[i] * y
            for j in range(3):
                a[i][j] += w * r[i] * r[j]

    # Gaussian elimination with partial pivoting
    aug = [a[i] + [rhs[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-30:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(col + 1, 3):
            factor = aug[r][col] / aug[col][col]
            for j in range(col, 4):
                aug[r][j] -= factor * aug[col][j]
    sol = [0.0] * 3
    for i in range(2, -1, -1):
        sol[i] = (aug[i][3] - sum(aug[i][j] * sol[j] for j in range(i + 1, 3))) / aug[i][i]
    return sol[0], sol[1], sol[2]


def _mean_rel_err_pct(ys: list[float], preds: list[float]) -> float:
    errs = [100.0 * abs(y - p) / abs(y) for y, p in zip(ys, preds) if y != 0.0]
    return sum(errs) / len(errs) if errs else 0.0


def fit_launch_cost(
    per_cycle_s: dict[int, float],
    cycles: int | None = None,
    weighted: bool = True,
) -> dict[str, Any]:
    """Fit y(M) = c + s * launch_rate(M, cycles) [+ b * M if U-shaped saturation detected].

    Returns c (steady s/cycle), s (launch overhead s), b (saturation s/cycle/M, 0.0 if none),
    n_rec = s/c, residual_pct (mean absolute % residual), responds_to_m (n_rec > 0.05),
    saturated (bool), and cycles (int | None).
    """
    pts = sorted((int(m), float(y)) for m, y in per_cycle_s.items() if int(m) > 0)
    distinct_m = {m for m, _ in pts}
    if len(distinct_m) < 2:
        raise ValueError("fit_launch_cost requires at least 2 distinct positive M values")

    ms = [float(m) for m, _ in pts]
    xs = [launch_rate(m, cycles) for m, _ in pts]
    ys = [y for _, y in pts]

    if len(set(xs)) < 2:
        # All tested M values yield the same discrete launch count -> cannot separate c and s
        raise ValueError("fit_launch_cost: all M values produce the same launch count")

    ws = [(1.0 / (y * y)) if (weighted and y > 0.0) else 1.0 for y in ys]
    c, s = _solve_2x2_wls(xs, ys, ws)
    b = 0.0
    saturated = False
    preds2 = [c + s * x for x in xs]
    res2 = _mean_rel_err_pct(ys, preds2)

    # Guarded saturation check: only activate +b*M when >= 4 points show a genuine U-turn
    min_y = min(ys)
    if len(pts) >= 4 and min_y > 0.0 and ys[-1] > min_y * 1.02:
        sol3 = _solve_3x3_wls(xs, ms, ys, ws)
        if sol3 is not None:
            c3, s3, b3 = sol3
            if c3 > 0.0 and s3 > 0.0 and b3 > 0.0:
                preds3 = [c3 + s3 * x + b3 * m for x, m in zip(xs, ms)]
                res3 = _mean_rel_err_pct(ys, preds3)
                if res3 < res2 * 0.5:
                    c, s, b = c3, s3, b3
                    res2 = res3
                    saturated = True

    n_rec = (s / c) if c > 0.0 else 0.0
    responds_to_m = bool(c > 0.0 and n_rec > 0.05)

    return {
        "c": c,
        "s": s,
        "b": b,
        "n_rec": n_rec,
        "residual_pct": res2,
        "responds_to_m": responds_to_m,
        "saturated": saturated,
        "cycles": int(cycles) if cycles is not None else None,
    }


def predict_per_cycle(
    c: float,
    s: float,
    m: int,
    cycles: int | None = None,
    b: float = 0.0,
) -> float:
    """Predict seconds per cycle at batch size m."""
    return c + s * launch_rate(m, cycles) + b * m


def recommend_m(
    n_rec: float,
    cycles: int | None = None,
    s: float = 0.0,
    b: float = 0.0,
) -> int:
    """Recommended batch size M.

    - If saturation b > 0 (and s > 0): interior optimum M* = round(sqrt(s / b)).
    - Otherwise: smallest M >= 1 reaching >= 90% of M->inf throughput: ceil(9 * N_rec).
    - When `cycles` N is known: caps at N and snaps down to the smallest Pareto-optimal
      M that achieves the exact same discrete launch count ceil(N / M).
    """
    if b > 0.0 and s > 0.0:
        m_raw = max(1, round(math.sqrt(s / b)))
    elif n_rec <= 0.0:
        m_raw = 1
    else:
        m_raw = max(1, math.ceil(9.0 * n_rec))

    if cycles is not None and cycles > 0:
        m_raw = min(m_raw, cycles)
        launches = math.ceil(cycles / m_raw)
        # Smallest M achieving the exact same number of launches `launches`
        m_raw = max(1, math.ceil(cycles / launches))

    return m_raw


def fix_ceiling(total: float, stage: float) -> float:
    """Upper-bound whole-test speedup if `stage` cost zero (Amdahl ceiling)."""
    if total <= 0.0 or stage >= total:
        return math.inf
    return total / (total - stage)


def amdahl(total: float, stage_old: float, stage_new: float) -> float:
    """Predicted whole-test speedup when a stage changes from stage_old to stage_new."""
    denom = total - stage_old + stage_new
    if denom <= 0.0:
        return math.inf
    return total / denom
