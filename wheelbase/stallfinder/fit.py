"""Launch-cost fit and speed-up ceilings for the stall finder (pure stdlib)."""
import math


def fit_launch_cost(per_cycle_s: dict[int, float]) -> dict:
    """Least-squares fit of per-cycle time y = c + s/M over M.

    Returns c (fixed cost), s (M-dependent cost), n_rec = s/c, the RMS relative
    residual in percent, and responds_to_m (n_rec > 0.05).
    """
    if len(per_cycle_s) < 2:  # dict keys are already distinct M values
        raise ValueError("launch-cost fit needs at least two distinct M values")
    xs = [1.0 / m for m in per_cycle_s]
    ys = list(per_cycle_s.values())
    n = len(xs)
    xbar = sum(xs) / n
    ybar = sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    s = sxy / sxx
    c = ybar - s * xbar
    n_rec = s / c if c else math.inf
    sq = [((c + s * x) - y) ** 2 / y ** 2 for x, y in zip(xs, ys)]
    residual_pct = math.sqrt(sum(sq) / n) * 100
    return {"c": c, "s": s, "n_rec": n_rec,
            "residual_pct": residual_pct, "responds_to_m": n_rec > 0.05}


def predict_per_cycle(c: float, s: float, m: int) -> float:
    return c + s / m


def recommend_m(n_rec: float) -> int:
    return max(1, math.ceil(9 * n_rec))


def fix_ceiling(total: float, stage: float) -> float:
    """Max speed-up if `stage` were made free."""
    if total == stage:
        return math.inf
    return total / (total - stage)


def amdahl(total: float, stage_old: float, stage_new: float) -> float:
    """Overall speed-up when `stage_old` is replaced by `stage_new`."""
    return total / (total - stage_old + stage_new)
