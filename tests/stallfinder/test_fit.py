import pytest

from wheelbase.stallfinder.fit import (
    amdahl,
    fit_launch_cost,
    fix_ceiling,
    launch_rate,
    predict_per_cycle,
    recommend_m,
)


def test_fit_recovers_known_c_s():
    pts = {m: 100e-6 + 450e-6 / m for m in (1, 2, 8, 64)}
    f = fit_launch_cost(pts)
    assert f["c"] == pytest.approx(100e-6, rel=1e-6)
    assert f["n_rec"] == pytest.approx(4.5, rel=1e-6)
    assert f["responds_to_m"] is True
    assert f["saturated"] is False
    assert predict_per_cycle(f["c"], f["s"], 16) == pytest.approx(100e-6 + 450e-6 / 16, rel=1e-6)


def test_discrete_ceiling_exact_on_non_divisible_m():
    # N=8 cycles, M=6 runs ceil(8/6)=2 launches (same as M=4), NOT 8/6=1.333
    c_true, s_true, n = 900e-6, 8000e-6, 8
    pts = {m: c_true + s_true * launch_rate(m, n) for m in (1, 2, 4, 8)}
    f = fit_launch_cost(pts, cycles=n)
    assert f["c"] == pytest.approx(c_true, rel=1e-6)
    assert f["s"] == pytest.approx(s_true, rel=1e-6)
    # Holdout M=6 matches exact discrete prediction
    pred_6 = predict_per_cycle(f["c"], f["s"], 6, cycles=n)
    actual_6 = c_true + s_true * (2 / 8)
    assert pred_6 == pytest.approx(actual_6, rel=1e-6)


def test_wls_handles_1000x_dynamic_range():
    # N_rec = 500 -> M=1 is 501x slower than c; add 1% noise at M=1 and check c stays tight
    c_true, s_true = 10e-6, 5000e-6
    pts = {
        1: (c_true + s_true / 1) * 1.01,
        10: c_true + s_true / 10,
        100: c_true + s_true / 100,
        1000: c_true + s_true / 1000,
    }
    f_wls = fit_launch_cost(pts, weighted=True)
    f_ols = fit_launch_cost(pts, weighted=False)
    err_wls = abs(f_wls["c"] - c_true) / c_true
    err_ols = abs(f_ols["c"] - c_true) / c_true
    assert err_wls < 0.05
    assert err_wls < err_ols


def test_saturation_finds_interior_optimum():
    # y(M) = 100us + 1000us/M + 2.5us*M -> M* = sqrt(1000 / 2.5) = 20
    c_true, s_true, b_true = 100e-6, 1000e-6, 2.5e-6
    pts = {m: c_true + s_true / m + b_true * m for m in (1, 4, 16, 64, 128)}
    f = fit_launch_cost(pts)
    assert f["saturated"] is True
    assert f["b"] == pytest.approx(b_true, rel=1e-5)
    assert recommend_m(f["n_rec"], s=f["s"], b=f["b"]) == 20
    # Holdout at M=20 is exact
    pred_20 = predict_per_cycle(f["c"], f["s"], 20, b=f["b"])
    assert pred_20 == pytest.approx(c_true + s_true / 20 + b_true * 20, rel=1e-5)


def test_pareto_recommend_m_never_wastes_partial_batch():
    # For N=8, M=6 gives 2 launches; Pareto snap must give M=4 (same 2 launches, smaller batch)
    assert recommend_m(0.5, cycles=8) == 4  # ceil(9*0.5)=5 -> ceil(8/5)=2 launches -> snap to 4


def test_flat_sweep_does_not_respond():
    assert not fit_launch_cost({1: 1e-3, 4: 1e-3, 16: 1e-3})["responds_to_m"]


def test_fit_needs_two_m():
    with pytest.raises(ValueError):
        fit_launch_cost({4: 1e-3})


def test_recommend_m():
    assert recommend_m(4.52) == 41
    assert recommend_m(0.0) == 1
    assert recommend_m(0.22) == 2


def test_ceilings():
    assert fix_ceiling(10, 9) == pytest.approx(10)
    assert amdahl(10, 4, 1) == pytest.approx(10 / 7)
