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
