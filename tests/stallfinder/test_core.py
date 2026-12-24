import sys
import pytest

import wheelbase.stallfinder as sf
from wheelbase.stallfinder.core import _spin


def test_stage_times_and_nesting():
    with sf.session("t") as s:
        with s.stage("a"):
            _spin(0.02)
            with s.stage("b"):
                _spin(0.01)
    r = s.result()
    assert abs(r["stages"]["a"]["seconds"] - 0.03) < 0.005
    assert abs(r["stages"]["a/b"]["seconds"] - 0.01) < 0.003
    assert r["failed"] is False and r["wall_s"] >= 0.03


def test_repeated_stage_accumulates():
    with sf.session("t") as s:
        for _ in range(5):
            with s.stage("x"):
                _spin(0.002)
    assert s.result()["stages"]["x"]["count"] == 5


def test_exception_recorded_and_propagates():
    with pytest.raises(ValueError):
        with sf.session("t") as s:
            with s.stage("boom"):
                _spin(0.005)
                raise ValueError("expected")
    r = s.result()
    assert r["failed"] is True
    assert r["stages"]["boom"]["seconds"] > 0.004


def test_sync_called_at_every_boundary():
    calls = []
    with sf.session("t", device="cuda", sync=lambda: calls.append(1)) as s:
        with s.stage("a"):
            pass
    assert s.result()["sync_count"] == len(calls) >= 2


def test_cuda_without_torch_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError):
        with sf.session("t", device="cuda"):
            pass


def test_cpu_works_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with sf.session("t", device="cpu") as s:
        with s.stage("work"):
            _spin(0.001)
    assert s.result()["stages"]["work"]["seconds"] > 0


def test_plan_overrides_loop_m(monkeypatch):
    monkeypatch.setenv("WHEELBASE_SF_PLAN", '{"loop_m": {"sim": 16}}')
    with sf.session("t") as s:
        with s.loop("sim", cycles=64, m=64) as lp:
            assert lp.m == 16
    assert s.result()["loops"]["sim"] == {
        "cycles": 64,
        "m": 16,
        "seconds": pytest.approx(0, abs=0.01),
    }


def test_overhead_measured_and_small():
    with sf.session("t") as s:
        pass
    assert 0 < s.result()["overhead_s"] < 20e-6


def test_output_digest_stable():
    a, b = sf.session("a"), sf.session("b")
    with a as s1:
        s1.output([1, 2])
    with b as s2:
        s2.output([1, 2])
    assert s1.result()["output_digest"] == s2.result()["output_digest"]
