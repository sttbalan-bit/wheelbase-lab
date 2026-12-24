"""pytest plugin providing the `stalls` Session fixture and terminal stall summary.

Enable with: `pytest -p wheelbase.stallfinder.pytest_plugin`
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

import pytest

from .core import Session, session
from .report import summarize

_RECORDS_KEY = "_stallfinder_records"


def _sanitize_nodeid(nodeid: str) -> str:
    return re.sub(r"[/:\[\]\\]+", "_", nodeid).strip("_")


@pytest.fixture
def stalls(request: pytest.FixtureRequest) -> Iterator[Session]:
    device = os.environ.get("STALLS_DEVICE", "cpu")
    sess = session(request.node.nodeid, device=device)
    with sess:
        yield sess

    summary = summarize([sess.result()])
    root = Path(str(request.config.rootpath))
    out_dir = root / "results" / "stalls"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{_sanitize_nodeid(request.node.nodeid)}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    records: list[tuple[str, dict[str, Any]]] = getattr(request.config, _RECORDS_KEY, [])
    records.append((request.node.nodeid, summary))
    setattr(request.config, _RECORDS_KEY, records)


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    records: list[tuple[str, dict[str, Any]]] = getattr(config, _RECORDS_KEY, [])
    if not records:
        return
    terminalreporter.section("stallfinder summary")
    for nodeid, summary in records:
        if summary["ranking"]:
            top = summary["ranking"][0]
            share = summary["stages"][top]["share_pct"]
            terminalreporter.write_line(f"{nodeid}: biggest stall {top} {share:.1f}%")
        else:
            terminalreporter.write_line(f"{nodeid}: no stages recorded")
