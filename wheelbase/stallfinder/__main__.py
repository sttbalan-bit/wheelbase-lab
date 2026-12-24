"""CLI entry point: `python -m wheelbase.stallfinder run|selfcheck ...`."""

from __future__ import annotations

import argparse
import json
import sys

from .report import to_markdown
from .runner import RunnerError, run
from .selfcheck import selfcheck


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        idx = raw.index("--")
        own_argv, script_args = raw[:idx], raw[idx + 1 :]
    else:
        own_argv, script_args = raw, []

    ap = argparse.ArgumentParser(prog="python -m wheelbase.stallfinder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a script with cold/warm split and optional M sweep")
    p_run.add_argument("script", help="Path to Python script defining main(argv)")
    p_run.add_argument("--repeats", type=int, default=5)
    p_run.add_argument("--sweep-m", type=int, nargs="+", default=None)
    p_run.add_argument("--holdout", type=int, default=None)
    p_run.add_argument("--loop", default=None)
    p_run.add_argument("--python", default=sys.executable)
    p_run.add_argument("--out", default=None)

    sub.add_parser("selfcheck", help="Run synthetic CPU self-check suite")

    a = ap.parse_args(own_argv)

    if a.cmd == "selfcheck":
        res = selfcheck()
        print(json.dumps(res, indent=2))
        ok = all(v for k, v in res.items() if k.endswith("_ok"))
        return 0 if ok else 1

    try:
        summary = run(
            script=a.script,
            args=script_args,
            repeats=a.repeats,
            sweep_m=a.sweep_m,
            holdout=a.holdout,
            loop=a.loop,
            python=a.python,
            out=a.out,
        )
    except RunnerError as exc:
        print(str(exc), file=sys.stderr)
        return exc.returncode
    except ValueError as exc:
        print(f"stallfinder: {exc}", file=sys.stderr)
        return 2

    print(to_markdown(summary), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
