import argparse
import sys

from .report import to_markdown
from .runner import run


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="wheelbase.stallfinder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("script")
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--sweep-m", type=int, nargs="+")
    r.add_argument("--holdout", type=int)
    r.add_argument("--loop")
    r.add_argument("--out")
    sub.add_parser("selfcheck")
    a = ap.parse_args(argv)
    if a.cmd == "selfcheck":
        from .selfcheck import selfcheck
        res = selfcheck()
        print("\n".join(f"{k}: {v}" for k, v in res.items()))
        return 0 if all(v for k, v in res.items() if k.endswith("_ok")) else 1
    try:
        s = run(a.script, rest, a.repeats, a.sweep_m, a.holdout, a.loop, out=a.out)
    except (RuntimeError, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    print(to_markdown(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
