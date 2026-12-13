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


def test_internal_digest_disagreement_is_unsafe(tmp_path):
    t = tmp_path / "nd.py"
    t.write_text("import os\nimport wheelbase.stallfinder as sf\n\n"
                 "def main(argv):\n    with sf.session('nd') as s:\n"
                 "        with s.loop('sim', cycles=8, m=1) as lp:\n            sf._spin(8 * 50e-6 + (8 / lp.m) * 200e-6)\n"
                 "        s.output(os.getpid())\n")
    r = run(str(t), [], repeats=3, sweep_m=[1, 4], holdout=16, loop="sim", out=str(tmp_path / "r.json"))
    assert r["loops"]["sim"]["status"] == "unsafe"


def test_temp_files_not_in_system_temp(tmp_path, monkeypatch):
    import tempfile
    from wheelbase.stallfinder import runner
    dirs = []
    real = tempfile.mkstemp
    monkeypatch.setattr(runner.tempfile, "mkstemp", lambda **k: (dirs.append(k.get("dir")), real(**k))[1])
    run(TOY, [], repeats=2, out=str(tmp_path / "r.json"))
    assert dirs and all(d == tmp_path and d != tempfile.gettempdir() for d in dirs)


def test_unknown_loop_name_is_value_error(tmp_path):
    with pytest.raises(ValueError, match="loop 'nope' not found.*sim"):
        run(TOY, [], repeats=2, sweep_m=[1, 4], loop="nope", out=str(tmp_path / "r.json"))


def test_main_without_session_is_value_error(tmp_path):
    s = tmp_path / "nosess.py"
    s.write_text("def main(argv):\n    pass\n")
    with pytest.raises(ValueError, match="opened no sf.session"):
        run(str(s), [], out=str(tmp_path / "o.json"))
