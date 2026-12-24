def test_plugin_writes_report(pytester):
    pytester.makepyfile("def test_x(stalls):\n    with stalls.stage('work'): pass\n")
    r = pytester.runpytest("-p", "wheelbase.stallfinder.pytest_plugin")
    r.assert_outcomes(passed=1)
    assert list((pytester.path / "results" / "stalls").glob("*.json"))
    r.stdout.fnmatch_lines(["*biggest stall work*"])
