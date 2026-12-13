"""pytest plugin: `stalls` fixture times a test's stages; enable with -p wheelbase.stallfinder.pytest_plugin."""
import json
import os
import re

import pytest

from wheelbase.stallfinder import core, report

_LINES = pytest.StashKey[list]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.when == "call":
        item._stalls_failed = rep.failed


@pytest.fixture
def stalls(request):
    node = request.node
    s = core.session(node.nodeid, os.environ.get("STALLS_DEVICE", "cpu"))
    s.__enter__()
    yield s
    failed = getattr(node, "_stalls_failed", False)
    s.__exit__(AssertionError if failed else None, None, None)
    res = s.result()
    path = request.config.rootpath / "results" / "stalls" / (re.sub(r'[^\w.\-]', "_", node.nodeid) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res), encoding="utf-8")
    lines = request.config.stash.setdefault(_LINES, [])
    if res["stages"]:
        rs = report.summarize([res])
        top = rs["ranking"][0]
        lines.append(f"{node.nodeid}: biggest stall {top} {rs['stages'][top]['share_pct']:.1f}%")
    else:
        lines.append(f"{node.nodeid}: no stages recorded")


def pytest_terminal_summary(terminalreporter, config):
    for line in config.stash.get(_LINES, []):
        terminalreporter.write_line(line)
