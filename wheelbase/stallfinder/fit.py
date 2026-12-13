"""Launch-cost fit and speed-up ceilings for the stall finder (pure stdlib)."""
import math


def _lstsq(cols, ys):
    """Least squares for y = sum(b_j * col_j) via normal equations (2 or 3 columns, pure stdlib)."""
    k = len(cols)
    a = [[sum(ci * cj for ci, cj in zip(cols[i], cols[j])) for j in range(k)] for i in range(k)]
    r = [sum(ci * y for ci, y in zip(cols[i], ys)) for i in range(k)]
    for i in range(k):  # Gauss-Jordan; the M columns are independent for >= k distinct M
        piv = a[i][i]
        a[i] = [v / piv for v in a[i]]
        r[i] /= piv
        for j in range(k):
            if j != i:
                f = a[j][i]
                a[j] = [vj - f * vi for vj, vi in zip(a[j], a[i])]
                r[j] -= f * r[i]
    return r


def _rms_pct(pred, ys):
    return math.sqrt(sum((p - y) ** 2 / y ** 2 for p, y in zip(pred, ys)) / len(ys)) * 100


def fit_launch_cost(per_cycle_s: dict[int, float]) -> dict:
    """Least-squares fit of per-cycle time y = c + s/M (+ k*M) over M.

    The k*M term (per-cycle cost that grows with batch size: cache / memory pressure, which
    makes the curve U-shaped) is used only with >= 3 distinct M, when it comes out positive
    and the 2-term fit misses by more than K_MISS_PCT; otherwise k = 0 (the original formula).
    Returns c, s, k, n_rec = s/c, the RMS relative residual of the 2-term fit in percent
    (the 3-term fit through 3 points is exact, so the held-out M is its real test), and
    responds_to_m (n_rec > 0.05).
    """
    if len(per_cycle_s) < 2:  # dict keys are already distinct M values
        raise ValueError("launch-cost fit needs at least two distinct M values")
    ms = list(per_cycle_s)
    ys = list(per_cycle_s.values())
    ones, inv = [1.0] * len(ms), [1.0 / m for m in ms]
    c, s = _lstsq([ones, inv], ys)
    residual_pct = _rms_pct([c + s / m for m in ms], ys)
    k = 0.0
    if len(ms) >= 3 and residual_pct > K_MISS_PCT:
        c3, s3, k3 = _lstsq([ones, inv, [float(m) for m in ms]], ys)
        if k3 > 0 and c3 > 0:
            c, s, k = c3, s3, k3
    n_rec = s / c if c else math.inf
    return {"c": c, "s": s, "k": k, "n_rec": n_rec,
            "residual_pct": residual_pct, "responds_to_m": n_rec > 0.05}


# shortcut: fixed 5% switch to the k*M term; a held-out M still gates every recommendation.
K_MISS_PCT = 5.0


def predict_per_cycle(c: float, s: float, m: int, k: float = 0.0) -> float:
    return c + s / m + k * m


def recommend_m(n_rec: float, s: float = 0.0, k: float = 0.0) -> int:
    """90% of M->inf throughput, max(1, ceil(9*n_rec)); with k > 0, the integer M nearest
    the minimum of s/M + k*M (M* = sqrt(s/k))."""
    if k > 0 and s > 0:
        lo = max(1, math.floor(math.sqrt(s / k)))
        return min((lo, lo + 1), key=lambda m: s / m + k * m)
    return max(1, math.ceil(9 * n_rec))


def fix_ceiling(total: float, stage: float) -> float:
    """Max speed-up if `stage` were made free."""
    if total == stage:
        return math.inf
    return total / (total - stage)


def amdahl(total: float, stage_old: float, stage_new: float) -> float:
    """Overall speed-up when `stage_old` is replaced by `stage_new`."""
    return total / (total - stage_old + stage_new)
