import pytest

from wheelbase.stallfinder.fit import fit_launch_cost, recommend_m, fix_ceiling, amdahl


def test_fit_recovers_known_c_s():
    pts = {m: 100e-6 + 450e-6 / m for m in (1, 2, 8, 64)}
    f = fit_launch_cost(pts)
    assert f["c"] == pytest.approx(100e-6, rel=1e-6) and f["n_rec"] == pytest.approx(4.5, rel=1e-6)
    assert f["responds_to_m"]

def test_flat_sweep_does_not_respond():
    assert not fit_launch_cost({1: 1e-3, 4: 1e-3, 16: 1e-3})["responds_to_m"]

def test_fit_needs_two_m():
    with pytest.raises(ValueError): fit_launch_cost({4: 1e-3})

def test_recommend_m():
    assert recommend_m(4.52) == 41 and recommend_m(0.0) == 1 and recommend_m(0.22) == 2

def test_ceilings():
    assert fix_ceiling(10, 9) == pytest.approx(10) and amdahl(10, 4, 1) == pytest.approx(10 / 7)

def test_u_curve_uses_k_term_and_recommends_minimum():
    c, s, k = 0.030, 0.107, 0.0055  # airflow CPU fit: best M = sqrt(s/k) ~ 4.4
    f = fit_launch_cost({m: c + s / m + k * m for m in (1, 2, 16)})
    assert f["k"] == pytest.approx(k, rel=1e-6) and f["c"] == pytest.approx(c, rel=1e-6)
    assert recommend_m(f["n_rec"], f["s"], f["k"]) == 4

def test_monotone_curve_keeps_k_zero():
    f = fit_launch_cost({m: 100e-6 + 450e-6 / m for m in (1, 4, 16)})
    assert f["k"] == 0.0 and recommend_m(f["n_rec"], f["s"], f["k"]) == 41
