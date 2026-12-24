"""Subprocess worker that imports a target script once and invokes main(argv) N times."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        idx = raw.index("--")
        own_argv, script_args = raw[:idx], raw[idx + 1 :]
    else:
        own_argv, script_args = raw, []

    ap = argparse.ArgumentParser(prog="wheelbase.stallfinder._worker")
    ap.add_argument("script")
    ap.add_argument("--times", type=int, default=1)
    ap.add_argument("--plan-list", default=None, help="JSON file with list of plan dicts")
    a = ap.parse_args(own_argv)

    if not os.path.exists(a.script):
        print(f"stallfinder: script not found: {a.script}", file=sys.stderr)
        return 2

    # Allow sibling imports in the script's directory
    script_dir = os.path.dirname(os.path.abspath(a.script))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    ns = runpy.run_path(a.script, run_name="__sf__")
    fn = ns.get("main")
    if not callable(fn):
        print(
            f"stallfinder: {a.script} does not define main(argv)",
            file=sys.stderr,
        )
        return 2

    if a.plan_list:
        with open(a.plan_list, encoding="utf-8") as fh:
            plans = json.load(fh)
        for plan in plans:
            if plan is None:
                os.environ.pop("WHEELBASE_SF_PLAN", None)
            else:
                os.environ["WHEELBASE_SF_PLAN"] = json.dumps(plan)
            fn(list(script_args))
    else:
        for _ in range(a.times):
            fn(list(script_args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
