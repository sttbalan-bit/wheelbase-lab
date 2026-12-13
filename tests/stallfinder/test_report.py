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
    assert ok["status"] == "verified" and ok["recommended_m"] == 8  # 9*n_rec = 36, capped at largest measured M (holdout 8)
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


def _loop_summary(**kw):
    loops = {"L": {"cycles": 100, "m": 1, "seconds": 5.0}}
    sw = {"L": dict({"per_cycle_s": {1: 0.05, 2: 0.03, 4: 0.02}, "holdout_m": 8,
                     "holdout_s": 0.015, "digests": {1: "x", 2: "x"}}, **kw)}
    return summarize([run(a=5.0, wall=9.0, loops=loops)], sweep=sw)


def test_verdict_exact_strings():
    assert summarize([run()])["verdict"][0] == "Biggest stall: a (60.0%, ceiling 2.20x)."
    v = _loop_summary()["verdict"][1]
    assert v.startswith("Batching L: predicted ") and v.endswith("x whole-test, held-out error 0.0% (verified).")
    assert _loop_summary(holdout_m=None, holdout_s=None)["verdict"][1].endswith("(unverified).")


def test_unsafe_beats_degenerate():
    s = _loop_summary(per_cycle_s={1: 0.5, 2: 0.3, 4: 0.1}, digests={1: "x", 2: "y"})
    assert s["loops"]["L"]["status"] == "unsafe"


def test_no_recommendation_for_blocked_statuses():
    cases = {"withheld": dict(holdout_s=0.015 / 0.8), "unsafe": dict(digests={1: "x", 2: "y"}),
             "no-response": dict(per_cycle_s={1: 0.05, 2: 0.05})}
    for status, kw in cases.items():
        s = _loop_summary(**kw)
        l = s["loops"]["L"]
        assert l["status"] == status and l["recommended_m"] is None and l["pred_whole_x"] is None
        assert s["verdict"][1] == f"Batching L: no recommendation ({status})."
        assert "recommended M" not in to_markdown(s)


def test_batching_line_predicted_x_and_already_batched():
    x = _loop_summary()["loops"]["L"]["pred_whole_x"]  # m=1: 5.0 s -> rec M capped at 8: 100*(0.01+0.04/8) s
    assert x == pytest.approx(9 / (9 - 5.0 + 100 * (0.01 + 0.04 / 8)), rel=1e-3)
    loops = {"L": {"cycles": 100, "m": 64, "seconds": 1.0}}
    sw = {"L": {"per_cycle_s": {1: 0.05, 2: 0.03, 4: 0.02}, "holdout_m": 8,
                "holdout_s": 0.015, "digests": {1: "x"}}}
    s = summarize([run(wall=9.0, loops=loops)], sweep=sw)
    l = s["loops"]["L"]
    assert l["recommended_m"] is None and l["pred_whole_x"] is None and l["already_batched"]
    assert s["verdict"][1] == "Batching L: already batched at M=64 (>= recommended M), no gain (verified)."
    assert ", recommended M" not in to_markdown(s)


def test_overhead_in_microseconds():
    assert "timer overhead 1000.0 us" in to_markdown(summarize([run()]))


def test_u_curve_recommends_smaller_m_with_gain():
    c, sc, k = 0.030, 0.107, 0.0055
    t = lambda m: c + sc / m + k * m
    loops = {"L": {"cycles": 48, "m": 16, "seconds": 48 * t(16)}}
    sw = {"L": {"per_cycle_s": {m: t(m) for m in (1, 2, 16)}, "holdout_m": 8,
                "holdout_s": t(8), "digests": {1: "x"}}}
    s = summarize([run(wall=10.0, loops=loops)], sweep=sw)
    l = s["loops"]["L"]
    assert l["status"] == "verified" and l["recommended_m"] == 4 and not l.get("already_batched")
    assert l["pred_whole_x"] == pytest.approx(10 / (10 - 48 * t(16) + 48 * t(4)), rel=1e-6)
    assert "k=0.0055 (batch-size penalty)" in to_markdown(s)


def test_launch_bound_gpu_caps_m_at_cycles_and_gain_is_positive():
    # airflow T4 48x128: c=0.01643, s=0.4952 per case, 16 cases at M=1, model overshoots measured loop
    c, sc = 0.01643, 0.4952
    loops = {"L": {"cycles": 16, "m": 1, "seconds": 7.709}}
    sw = {"L": {"per_cycle_s": {m: c + sc / m for m in (1, 2, 16)}, "holdout_m": 4,
                "holdout_s": c + sc / 4, "digests": {1: "x"}}}
    s = summarize([run(wall=7.710, loops=loops)], sweep=sw)
    l = s["loops"]["L"]
    assert l["recommended_m"] == 16
    r = (c + sc / 16) / (c + sc)
    assert l["pred_whole_x"] == pytest.approx(7.710 / (7.710 - 7.709 + 7.709 * r), rel=1e-6)
    assert l["pred_whole_x"] > 10


def test_huge_ceiling_is_capped_in_verdict():
    s = summarize([run(a=9.0, wall=9.0)])
    assert s["verdict"][0].endswith("ceiling >100x).")


def test_recommended_m_never_past_largest_measured_m():
    c, sc = 0.0007, 0.13  # launch-bound: 9*n_rec would be ~1700
    loops = {"L": {"cycles": 4800, "m": 1, "seconds": 4800 * (c + sc)}}
    sw = {"L": {"per_cycle_s": {m: c + sc / m for m in (1, 2, 16)}, "holdout_m": 8,
                "holdout_s": c + sc / 8, "digests": {1: "x"}}}
    l = summarize([run(wall=700.0, loops=loops)], sweep=sw)["loops"]["L"]
    assert l["recommended_m"] == 16
