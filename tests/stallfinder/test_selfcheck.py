from wheelbase.stallfinder.selfcheck import selfcheck


def test_selfcheck_all_pass():
    r = selfcheck()
    assert all(v for k, v in r.items() if k.endswith("_ok")), r
