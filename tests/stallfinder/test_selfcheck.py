from wheelbase.stallfinder.selfcheck import selfcheck


def test_selfcheck_all_pass():
    res = selfcheck()
    assert all(v for k, v in res.items() if k.endswith("_ok")), res
