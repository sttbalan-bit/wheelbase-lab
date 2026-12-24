import pytest

from wheelbase.stallfinder.report import summarize, to_markdown


def _rec(stages, wall_s, overhead_s=1e-6, loops=None, name="demo"):
    return {
        "name": name,
        "device": "cpu",
        "wall_s": wall_s,
        "failed": False,
        "overhead_s": overhead_s,
        "sync_count": 0,
        "stages": {k: {"seconds": v, "count": 1} for k, v in stages.items()},
        "loops": loops or {},
        "marks": {},
        "output_digest": "abc",
    }


def test_shares_ranking_ties_and_unstaged():
    warm = [
        _rec({"a": 6.0, "b": 3.0, "c": 1.0}, wall_s=11.0),
        _rec({"a": 6.0, "b": 3.0, "c": 1.0}, wall_s=11.0),
    ]
    s = summarize(warm)
    assert s["ranking"] == ["a", "b", "c"]
    assert s["stages"]["a"]["share_pct"] == pytest.approx(60.0)
    assert s["total"]["unstaged_pct"] == pytest.approx(9.09, abs=0.01)
    assert not any("unstaged" in w for w in s["warnings"])


def test_one_time_cost_from_cold():
    cold = _rec({"synth": 80.0, "sim": 1.0}, wall_s=81.0)
    warm = [_rec({"synth": 2.0, "sim": 1.0}, wall_s=3.0) for _ in range(3)]
    s = summarize(warm, cold=cold)
    assert s["stages"]["synth"]["one_time_s"] == pytest.approx(78.0)


def test_loop_status_rules():
    warm = [
        _rec(
            {"setup": 0.1, "sim": 0.1},
            wall_s=0.2,
            loops={"sim": {"cycles": 100, "m": 1, "seconds": 0.1}},
        )
    ]
    base_pts = {m: 100e-6 + 400e-6 / m for m in (1, 4, 16)}

    # verified
    s_ok = summarize(
        warm,
        sweep={"sim": {"per_cycle_s": base_pts, "holdout_m": 64, "holdout_s": 100e-6 + 400e-6 / 64, "digests": {"1": "h", "64": "h"}}},
    )
    assert s_ok["loops"]["sim"]["status"] == "verified"

    # withheld (err ~20%)
    pred_64 = 100e-6 + 400e-6 / 64
    s_wh = summarize(
        warm,
        sweep={"sim": {"per_cycle_s": base_pts, "holdout_m": 64, "holdout_s": pred_64 / 0.8, "digests": {"1": "h", "64": "h"}}},
    )
    assert s_wh["loops"]["sim"]["status"] == "withheld"
    assert s_wh["loops"]["sim"]["recommended_m"] is None

    # unsafe (digest differs)
    s_un = summarize(
        warm,
        sweep={"sim": {"per_cycle_s": base_pts, "holdout_m": 64, "holdout_s": pred_64, "digests": {"1": "h1", "64": "h2"}}},
    )
    assert s_un["loops"]["sim"]["status"] == "unsafe"

    # no-response (flat sweep)
    s_nr = summarize(
        warm,
        sweep={"sim": {"per_cycle_s": {1: 1e-3, 4: 1e-3, 16: 1e-3}, "holdout_m": 64, "holdout_s": 1e-3, "digests": {"1": "h", "64": "h"}}},
    )
    assert s_nr["loops"]["sim"]["status"] == "no-response"
    assert any("does not respond to m" in w for w in s_nr["warnings"])


def test_markdown_has_verdict():
    warm = [_rec({"a": 6.0, "b": 3.0, "c": 1.0}, wall_s=10.0)]
    md = to_markdown(summarize(warm))
    assert "Biggest stall: a" in md
