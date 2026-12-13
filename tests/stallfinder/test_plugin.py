import json

P = ("-p", "wheelbase.stallfinder.pytest_plugin")


def test_plugin_writes_report(pytester):
    pytester.makepyfile("def test_x(stalls):\n    with stalls.stage('work'): pass\n")
    r = pytester.runpytest(*P)
    r.assert_outcomes(passed=1)
    assert list((pytester.path / "results" / "stalls").glob("*.json"))
    r.stdout.fnmatch_lines(["*biggest stall work *%"])


def test_failed_and_empty(pytester):
    pytester.makepyfile(
        "def test_f(stalls):\n    with stalls.stage('w'): pass\n    assert 0\n"
        "def test_e(stalls):\n    pass\n")
    r = pytester.runpytest(*P)
    r.assert_outcomes(failed=1, passed=1)
    r.stdout.fnmatch_lines(["*test_e: no stages recorded"])
    f = next((pytester.path / "results" / "stalls").glob("*__test_f.json"))
    d = json.loads(f.read_text())
    assert d["failed"] and "w" in d["stages"]
    assert "/" not in f.name and ":" not in f.name
