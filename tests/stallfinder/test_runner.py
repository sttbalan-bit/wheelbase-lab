import subprocess
import sys
from pathlib import Path

import pytest

from wheelbase.stallfinder.runner import run

TOY = str(Path(__file__).parent / "fixtures" / "toy_test.py")


def test_cold_warm_split_catches_first_call_trap(tmp_path):
    r = run(TOY, [], repeats=3, out=str(tmp_path / "r.json"))
    st = r["stages"]["setup"]
    assert st["one_time_s"] == pytest.approx(0.028, abs=0.006) and st["warm_median_s"] < 0.004
    assert (tmp_path / "r.md").exists()


def test_sweep_fits_and_verifies(tmp_path):
    r = run(TOY, [], repeats=3, sweep_m=[1, 4, 16], holdout=64, loop="sim", out=str(tmp_path / "r.json"))
    lp = r["loops"]["sim"]
    assert lp["n_rec"] == pytest.approx(4.0, rel=0.10) and lp["status"] == "verified"
    assert abs(lp["holdout_err_pct"]) < 5


def test_holdout_in_sweep_rejected():
    with pytest.raises(ValueError):
        run(TOY, [], sweep_m=[1, 4], holdout=4, loop="sim")
    with pytest.raises(ValueError):
        run(TOY, [], sweep_m=[1], loop="sim")
    with pytest.raises(ValueError):
        run(TOY, [], sweep_m=[1, 4])


def test_script_without_main_fails_clearly(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("x = 1\n")
    p = subprocess.run([sys.executable, "-m", "wheelbase.stallfinder", "run", str(bad)],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "bad.py" in p.stderr and "main(argv)" in p.stderr
