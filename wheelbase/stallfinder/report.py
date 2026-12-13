"""Summary, gates and Markdown report for the stall finder (pure stdlib)."""
import math
from statistics import median

from .fit import amdahl, fit_launch_cost, fix_ceiling, predict_per_cycle, recommend_m


def _loop_report(name, fit_in, warm_loops, warm_total, warnings):
    fit = fit_launch_cost(fit_in["per_cycle_s"])
    out = dict(fit, recommended_m=None, holdout_err_pct=None, pred_whole_x=None)
    degenerate = fit["c"] <= 0 or not math.isfinite(fit["n_rec"])
    if degenerate:
        warnings.append("fit degenerate (c<=0)")
    else:
        hm, hs = fit_in.get("holdout_m"), fit_in.get("holdout_s")
        if hm is not None and hs:  # holdout_s is per-cycle seconds, like per_cycle_s
            out["holdout_err_pct"] = 100 * (hs - predict_per_cycle(fit["c"], fit["s"], hm, fit["k"])) / hs
    if len(set(fit_in.get("digests", {}).values())) > 1:
        out["status"] = "unsafe"  # outranks every other gate
    elif degenerate or not fit["responds_to_m"]:
        out["status"] = "no-response"
    elif out["holdout_err_pct"] is not None and abs(out["holdout_err_pct"]) > 15:
        out["status"] = "withheld"
    else:
        out["status"] = "verified" if out["holdout_err_pct"] is not None else "unverified"
    lp = warm_loops.get(name)
    out["current_m"] = lp["m"] if lp else None
    if out["status"] in ("verified", "unverified"):  # no recommendation otherwise
        rec = recommend_m(fit["n_rec"], fit["s"], fit["k"])
        # never extrapolate past the largest measured M (T4 airflow: the fit held within 5% up to
        # the swept M, then missed by 31-61% where the GPU saturated)
        rec = min(rec, max([*fit_in["per_cycle_s"], fit_in.get("holdout_m") or 0]))
        if lp:
            rec = min(rec, lp["cycles"])  # cannot batch more cycles than the loop has
        # with k = 0 un-batching never helps; with k > 0 a smaller M can be faster
        if lp and (rec == lp["m"] or (fit["k"] == 0 and rec < lp["m"])):
            out["already_batched"] = True  # no recommendation
        else:
            out["recommended_m"] = rec
            if lp:  # measured loop seconds scaled by the model's ratio: never negative, and
                # consistent with the fit even when the model misses the measured loop time
                f = lambda m: predict_per_cycle(fit["c"], fit["s"], m, fit["k"])
                out["pred_whole_x"] = amdahl(warm_total, lp["seconds"], lp["seconds"] * f(rec) / f(lp["m"]))
    return out


def summarize(warm, cold=None, sweep=None):
    warnings = []
    overhead = median(r["overhead_s"] for r in warm)
    warm_total = median(r["wall_s"] for r in warm)
    paths = {p for r in warm for p in r["stages"]}
    stages = {}
    for p in sorted(paths):
        vals = [r["stages"][p]["seconds"] for r in warm if p in r["stages"]]
        med = median(vals)
        cold_s = cold["stages"][p]["seconds"] if cold and p in cold["stages"] else None
        stages[p] = {"cold_s": cold_s, "warm_median_s": med, "spread_s": max(vals) - min(vals),
                     "one_time_s": None if cold_s is None else cold_s - med,
                     "count": max(r["stages"][p]["count"] for r in warm if p in r["stages"]),
                     "flags": ["below-resolution"] if med < 10 * overhead else []}
    top = [p for p in stages if "/" not in p]
    staged = sum(stages[p]["warm_median_s"] for p in top)
    for p, st in stages.items():
        st["share_pct"] = 100 * st["warm_median_s"] / staged if staged else 0.0
    for p in top:
        stages[p]["fix_ceiling_x"] = fix_ceiling(warm_total, stages[p]["warm_median_s"])
    ranking = sorted(top, key=lambda p: -stages[p]["warm_median_s"])
    ties = [[a, b] for a, b in zip(ranking, ranking[1:])
            if abs(stages[a]["warm_median_s"] - stages[b]["warm_median_s"])
            <= max(stages[a]["spread_s"], stages[b]["spread_s"])]
    unstaged = 100 * (warm_total - staged) / warm_total if warm_total else 0.0
    if unstaged > 10:
        warnings.append(f"unstaged time {unstaged:.1f}% > 10%: add stages")
    if any("below-resolution" in stages[p]["flags"] for p in ranking[:3]):
        warnings.append("ranking provisional: a top-3 stage is below timer resolution")
    warm_loops = {}
    for r in warm:
        warm_loops.update(r["loops"])
    loops = {n: _loop_report(n, f, warm_loops, warm_total, warnings)
             for n, f in (sweep or {}).items()}
    verdict = []
    if ranking:
        top1 = ranking[0]
        cx = stages[top1]["fix_ceiling_x"]
        verdict.append(f"Biggest stall: {top1} ({stages[top1]['share_pct']:.1f}%, "
                       + ("ceiling >100x)." if cx > 100 else f"ceiling {cx:.2f}x)."))
    for n, l in loops.items():
        if l.get("already_batched"):
            verdict.append(f"Batching {n}: already batched at M={l['current_m']} (>= recommended M), "
                           f"no gain ({l['status']}).")
        elif l["status"] in ("verified", "unverified"):
            e = l["holdout_err_pct"]
            x = l["pred_whole_x"]
            verdict.append(f"Batching {n}: predicted {'n/a' if x is None else f'{x:.2f}'}x whole-test, "
                           f"held-out error {'n/a' if e is None else f'{abs(e):.1f}'}% ({l['status']}).")
        else:
            verdict.append(f"Batching {n}: no recommendation ({l['status']}).")
    return {"stages": stages,
            "total": {"warm_s": warm_total, "cold_s": cold["wall_s"] if cold else None,
                      "unstaged_pct": unstaged, "overhead_s": overhead},
            "ranking": ranking, "ties": ties, "loops": loops,
            "warnings": warnings, "verdict": verdict}


def to_markdown(summary):
    t = summary["total"]
    lines = ["# Stall finder report", "", *summary["verdict"], "",
             f"Warm total {t['warm_s']:.3f} s, unstaged {t['unstaged_pct']:.1f}%, "
             f"timer overhead {t['overhead_s'] * 1e6:.1f} us", "",
             "| stage | warm median s | spread s | share % | cold s | one-time s | flags |",
             "|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:.3f}"
    for p, s in summary["stages"].items():
        lines.append(f"| {p} | {f(s['warm_median_s'])} | {f(s['spread_s'])} | {s['share_pct']:.1f} "
                     f"| {f(s['cold_s'])} | {f(s['one_time_s'])} | {', '.join(s['flags'])} |")
    if summary["ties"]:
        lines += ["", "Ties: " + "; ".join(f"{a} ~ {b}" for a, b in summary["ties"])]
    for n, l in summary["loops"].items():
        lines += ["", f"Loop {n}: status {l['status']}, c={l['c']:.4g}, s={l['s']:.4g}, "
                  + (f"k={l['k']:.4g} (batch-size penalty), " if l.get("k") else "")
                  + f"residual {l['residual_pct']:.1f}%"
                  + (f", recommended M {l['recommended_m']}" if l["recommended_m"] else "")]
    lines += ["", *[f"WARNING: {w}" for w in summary["warnings"]]]
    return "\n".join(lines) + "\n"
