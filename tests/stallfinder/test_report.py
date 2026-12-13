import pytest
from wheelbase.stallfinder.report import summarize, to_markdown


def run(a=6.0, b=3.0, c=1.0, wall=11.0, loops=None, overhead=0.001):
    return {"name": "t", "device": "cpu", "wall_s": wall, "failed": False,
            "overhead_s": overhead, "sync_count": 0,
            "stages": {"a": {"seconds": a, "count": 1}, "b": {"seconds": b, "count": 1},
                       "c": {"seconds": c, "count": 1}},
            "loops": loops or {}, "marks": {}, "output_digest": None}


def test_shares_ranking_ties_and_unstaged():
    s = summarize([run(), run()])
    assert s["ranking"] == ["a", "b", "c"]
    assert s["stages"]["a"]["share_pct"] == 60.0
    assert s["total"]["unstaged_pct"] == pytest.approx(9.09, 0.01)
    assert not any("unstaged" in w for w in s["warnings"])
    assert s["ties"] == []


def test_ties_and_below_resolution():
    r1, r2 = run(a=3.0, b=2.9), run(a=3.2, b=3.0, wall=10.0)
    s = summarize([r1, r2])
    assert ["a", "b"] in s["ties"]
    s = summarize([run(c=1e-6, overhead=0.01)])
    assert "below-resolution" in s["stages"]["c"]["flags"]


def test_one_time_cost_from_cold():
    cold = run(a=80.0)
    s = summarize([run(a=2.0, wall=6.0)], cold=cold)
    assert s["stages"]["a"]["one_time_s"] == pytest.approx(78.0)
    assert s["stages"]["a"]["cold_s"] == 80.0


def test_loop_status_rules():
    loops = {"L": {"cycles": 100, "m": 1, "seconds": 5.0}}
    warm = [run(a=5.0, wall=9.0, loops=loops)]
    # y = 0.01 + 0.04/M
    pc = {1: 0.05, 2: 0.03, 4: 0.02}
    d = {1: "x", 2: "x", 4: "x"}

    def st(**kw):
        sw = {"L": dict({"per_cycle_s": pc, "holdout_m": 8, "holdout_s": 0.015, "digests": d}, **kw)}
        return summarize(warm, sweep=sw)["loops"]["L"]

    ok = st()
    assert ok["status"] == "verified" and ok["recommended_m"] in (36, 37)
    assert ok["holdout_err_pct"] == pytest.approx(0.0, abs=1e-6)
    assert ok["pred_whole_x"] > 1
    assert st(holdout_s=0.015 / 0.8)["status"] == "withheld"  # measured 0.01875 vs 0.015 -> 20%
    assert st(digests={1: "x", 2: "y", 4: "x"})["status"] == "unsafe"
    assert st(per_cycle_s={1: 0.05, 2: 0.05, 4: 0.05})["status"] == "no-response"
    assert st(holdout_m=None, holdout_s=None)["status"] == "unverified"


def test_degenerate_fit_is_no_response():
    loops = {"L": {"cycles": 10, "m": 1, "seconds": 5.0}}
    sw = {"L": {"per_cycle_s": {1: 0.5, 2: 0.3, 4: 0.1}, "digests": {}}}  # c < 0
    s = summarize([run(loops=loops)], sweep=sw)
    assert s["loops"]["L"]["status"] == "no-response"
    assert "fit degenerate (c<=0)" in s["warnings"]


def test_markdown_has_verdict():
    assert "Biggest stall: a" in to_markdown(summarize([run()]))
