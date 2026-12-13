from wheelbase.stallfinder.selfcheck import selfcheck


def test_selfcheck_all_pass():
    r = selfcheck()
    assert all(v for k, v in r.items() if k.endswith("_ok")), r


def test_selfcheck_none_fit_fields_fail_not_crash(monkeypatch):
    from wheelbase.stallfinder import selfcheck as sc
    real = sc.run

    def fake(*a, **k):
        r = real(*a, **k)
        if "loops" in r and r["loops"]:
            r["loops"]["sim"].update(n_rec=None, holdout_err_pct=None)
        return r
    monkeypatch.setattr(sc, "run", fake)
    r = sc.selfcheck()
    assert r["fit_ok"] is False and r["holdout_ok"] is False
