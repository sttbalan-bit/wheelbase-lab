"""Summary statistics, validity gates, ranking, and Markdown reporting."""

from __future__ import annotations

import math
import statistics
from typing import Any

from .fit import amdahl, fit_launch_cost, fix_ceiling, predict_per_cycle, recommend_m


def _fmt_s(val: float | None) -> str:
    if val is None:
        return "-"
    if abs(val) < 1e-3:
        return f"{val * 1e6:.1f} us"
    if abs(val) < 1.0:
        return f"{val * 1e3:.2f} ms"
    return f"{val:.3f} s"


def summarize(
    warm: list[dict[str, Any]],
    cold: dict[str, Any] | None = None,
    sweep: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate warm repeats, optional cold run, and optional M-sweep into a report dict."""
    if not warm:
        raise ValueError("summarize requires at least one warm session result")

    warm_wall_s = float(statistics.median(r["wall_s"] for r in warm))
    cold_wall_s = float(cold["wall_s"]) if cold is not None else None
    overhead_s = float(statistics.median(r.get("overhead_s", 0.0) for r in warm))
    sync_count = int(statistics.median(r.get("sync_count", 0) for r in warm))

    all_paths: list[str] = []
    seen: set[str] = set()
    for src in (warm + ([cold] if cold is not None else [])):
        for p in src.get("stages", {}):
            if p not in seen:
                seen.add(p)
                all_paths.append(p)

    stages: dict[str, dict[str, Any]] = {}
    for path in all_paths:
        vals = [float(r["stages"][path]["seconds"]) for r in warm if path in r.get("stages", {})]
        counts = [int(r["stages"][path]["count"]) for r in warm if path in r.get("stages", {})]
        warm_med = float(statistics.median(vals)) if vals else 0.0
        spread = float(max(vals) - min(vals)) if vals else 0.0
        count = int(statistics.median(counts)) if counts else 0
        cold_s = (
            float(cold["stages"][path]["seconds"])
            if (cold is not None and path in cold.get("stages", {}))
            else None
        )
        one_time_s = (cold_s - warm_med) if cold_s is not None else None
        flags: list[str] = []
        if overhead_s > 0.0 and warm_med < 10.0 * overhead_s:
            flags.append("below-resolution")
        stages[path] = {
            "cold_s": cold_s,
            "warm_median_s": warm_med,
            "spread_s": spread,
            "share_pct": 0.0,
            "one_time_s": one_time_s,
            "count": count,
            "fix_ceiling_x": fix_ceiling(warm_wall_s, warm_med),
            "flags": flags,
        }

    top_level = [p for p in all_paths if "/" not in p]
    top_sum = sum(stages[p]["warm_median_s"] for p in top_level)

    for path in all_paths:
        if "/" not in path:
            denom = top_sum
        else:
            parent = path.rsplit("/", 1)[0]
            denom = stages[parent]["warm_median_s"] if parent in stages else top_sum
        stages[path]["share_pct"] = (
            100.0 * stages[path]["warm_median_s"] / denom if denom > 0.0 else 0.0
        )

    unstaged_pct = (
        100.0 * max(0.0, warm_wall_s - top_sum) / warm_wall_s
        if warm_wall_s > 0.0
        else 0.0
    )

    ranking = sorted(top_level, key=lambda p: stages[p]["warm_median_s"], reverse=True)

    ties: list[list[str]] = []
    for a, b in zip(ranking, ranking[1:]):
        sa, sb = stages[a], stages[b]
        if abs(sa["warm_median_s"] - sb["warm_median_s"]) <= max(sa["spread_s"], sb["spread_s"]):
            ties.append([a, b])
            if "tied" not in sa["flags"]:
                sa["flags"].append("tied")
            if "tied" not in sb["flags"]:
                sb["flags"].append("tied")

    warnings: list[str] = []
    if unstaged_pct > 10.0:
        warnings.append(f"unstaged gap is {unstaged_pct:.1f}% (> 10%): add stages")
    if any("below-resolution" in stages[p]["flags"] for p in ranking[:3]):
        warnings.append("ranking provisional: at least one top-3 stage is below timer resolution")

    loops_out: dict[str, dict[str, Any]] = {}
    for lname, sw in (sweep or {}).items():
        per_cycle_s = {int(k): float(v) for k, v in sw["per_cycle_s"].items()}

        # Resolve cycles from sweep payload or warm loop entries for exact ceil(N/M) math
        warm_loop_entries = [r["loops"][lname] for r in warm if lname in r.get("loops", {})]
        cycles_val: int | None = sw.get("cycles")
        if cycles_val is None and warm_loop_entries:
            cycles_val = int(warm_loop_entries[0]["cycles"])

        fit = fit_launch_cost(per_cycle_s, cycles=cycles_val)
        rec_m = recommend_m(fit["n_rec"], cycles=cycles_val, s=fit["s"], b=fit["b"])

        digests = sw.get("digests") or {}
        non_null_digests = {d for d in digests.values() if d is not None}
        digests_differ = len(non_null_digests) > 1

        holdout_m = sw.get("holdout_m")
        holdout_s = sw.get("holdout_s")
        holdout_err_pct: float | None = None
        if holdout_m is not None and holdout_s is not None:
            pred_h = predict_per_cycle(
                fit["c"], fit["s"], int(holdout_m), cycles=cycles_val, b=fit["b"]
            )
            holdout_err_pct = (
                100.0 * (float(holdout_s) - pred_h) / float(holdout_s)
                if float(holdout_s) != 0.0
                else 0.0
            )

        if digests_differ:
            status = "unsafe"
            warnings.append(f"loop '{lname}': outputs differ across M (batching unsafe)")
        elif not fit["responds_to_m"]:
            status = "no-response"
            warnings.append(f"loop '{lname}': loop does not respond to m")
        elif holdout_err_pct is not None and abs(holdout_err_pct) > 15.0:
            status = "withheld"
            warnings.append(
                f"loop '{lname}': held-out error {abs(holdout_err_pct):.1f}% > 15% (formula does not fit here)"
            )
        elif holdout_err_pct is not None:
            status = "verified"
        else:
            status = "unverified"

        if warm_loop_entries:
            cycles_eff = int(warm_loop_entries[0]["cycles"])
            cur_loop_s = float(statistics.median(e["seconds"] for e in warm_loop_entries))
            cur_m = int(warm_loop_entries[0]["m"])
        elif lname in stages:
            cycles_eff = cycles_val or 1
            cur_loop_s = stages[lname]["warm_median_s"]
            cur_m = min(per_cycle_s)
        else:
            cycles_eff = cycles_val or 1
            cur_m = min(per_cycle_s)
            cur_loop_s = per_cycle_s[cur_m]

        new_loop_s = cycles_eff * predict_per_cycle(
            fit["c"], fit["s"], rec_m, cycles=cycles_val, b=fit["b"]
        )
        pred_whole_x = amdahl(warm_wall_s, cur_loop_s, new_loop_s)

        loops_out[lname] = {
            **fit,
            "current_m": cur_m,
            "recommended_m": rec_m if status in ("verified", "unverified") else None,
            "holdout_m": int(holdout_m) if holdout_m is not None else None,
            "holdout_s": float(holdout_s) if holdout_s is not None else None,
            "holdout_err_pct": holdout_err_pct,
            "pred_whole_x": pred_whole_x,
            "status": status,
        }

    verdict: list[str] = []
    if ranking:
        top = ranking[0]
        ts = stages[top]
        ceil_str = "inf" if math.isinf(ts["fix_ceiling_x"]) else f"{ts['fix_ceiling_x']:.2f}x"
        verdict.append(f"Biggest stall: {top} ({ts['share_pct']:.1f}%, ceiling {ceil_str}).")
    for lname, lp in loops_out.items():
        st_name = lp["status"]
        if st_name == "no-response":
            verdict.append(f"Batching {lname}: loop does not respond to m (no recommendation).")
        elif st_name == "unsafe":
            verdict.append(f"Batching {lname}: unsafe (outputs differ across M).")
        elif st_name == "withheld":
            verdict.append(
                f"Batching {lname}: withheld (held-out error {abs(lp['holdout_err_pct']):.1f}%, formula does not fit here)."
            )
        else:
            err_str = (
                f"{abs(lp['holdout_err_pct']):.1f}%"
                if lp["holdout_err_pct"] is not None
                else "n/a"
            )
            sat_note = " [saturated M*]" if lp.get("saturated") else ""
            verdict.append(
                f"Batching {lname}: predicted {lp['pred_whole_x']:.2f}x whole-test "
                f"(recommend M={lp['recommended_m']}{sat_note}), held-out error {err_str} ({st_name})."
            )

    return {
        "name": warm[0].get("name", ""),
        "device": warm[0].get("device", "cpu"),
        "repeats": len(warm),
        "stages": stages,
        "total": {
            "warm_s": warm_wall_s,
            "cold_s": cold_wall_s,
            "unstaged_pct": unstaged_pct,
            "overhead_s": overhead_s,
            "sync_count": sync_count,
        },
        "ranking": ranking,
        "ties": ties,
        "loops": loops_out,
        "warnings": warnings,
        "verdict": verdict,
    }


def to_markdown(summary: dict[str, Any]) -> str:
    """Render a summarize() dict as a compact Markdown report."""
    tot = summary["total"]
    lines: list[str] = []
    title = summary.get("name") or "stallfinder"
    lines.append(f"## Stall Finder: {title} ({summary.get('device', 'cpu')})")
    lines.append("")
    lines.append(
        f"- Warm total: **{_fmt_s(tot['warm_s'])}** | "
        f"Cold total: **{_fmt_s(tot['cold_s'])}** | "
        f"Unstaged: **{tot['unstaged_pct']:.1f}%** | "
        f"Timer overhead: **{tot['overhead_s'] * 1e6:.2f} us/stage**"
    )
    lines.append("")
    lines.append("| Stage | Warm med | Spread | Share | Cold | One-time | Ceiling | Count | Flags |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")

    ordered: list[str] = []
    for top in summary["ranking"]:
        ordered.append(top)
        for path in summary["stages"]:
            if path.startswith(top + "/"):
                ordered.append(path)
    for path in summary["stages"]:
        if path not in ordered:
            ordered.append(path)

    for path in ordered:
        st_d = summary["stages"][path]
        ceil = st_d["fix_ceiling_x"]
        ceil_s = "inf" if math.isinf(ceil) else f"{ceil:.2f}x"
        flags_s = ", ".join(st_d["flags"]) if st_d["flags"] else "-"
        lines.append(
            f"| `{path}` | {_fmt_s(st_d['warm_median_s'])} | {_fmt_s(st_d['spread_s'])} | "
            f"{st_d['share_pct']:.1f}% | {_fmt_s(st_d['cold_s'])} | {_fmt_s(st_d['one_time_s'])} | "
            f"{ceil_s} | {st_d['count']} | {flags_s} |"
        )

    if summary["loops"]:
        lines.append("")
        lines.append("| Loop | c (us/cyc) | s (us) | N_rec | Rec M | Holdout err | Pred whole-test | Status |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for lname, lp in summary["loops"].items():
            rec_s = str(lp["recommended_m"]) if lp["recommended_m"] is not None else "-"
            if lp.get("saturated") and rec_s != "-":
                rec_s += "*"
            err_s = f"{lp['holdout_err_pct']:+.1f}%" if lp["holdout_err_pct"] is not None else "-"
            lines.append(
                f"| `{lname}` | {lp['c'] * 1e6:.2f} | {lp['s'] * 1e6:.2f} | "
                f"{lp['n_rec']:.2f} | {rec_s} | {err_s} | {lp['pred_whole_x']:.2f}x | {lp['status']} |"
            )

    if summary["warnings"]:
        lines.append("")
        lines.append("**Warnings:**")
        for w in summary["warnings"]:
            lines.append(f"- {w}")

    if summary["verdict"]:
        lines.append("")
        for v in summary["verdict"]:
            lines.append(f"**{v}**")

    return "\n".join(lines) + "\n"
