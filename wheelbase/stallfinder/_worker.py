"""Worker: import a target script once, call its main(args) N times in this process."""
import argparse
import os
import runpy
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--times", type=int, default=1)
    ap.add_argument("--warmup", action="store_true")  # one untimed call, output discarded
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    ns = runpy.run_path(a.script, run_name="__sf__")
    fn = ns.get("main")
    if not callable(fn):
        sys.stderr.write(f"stallfinder: {os.path.basename(a.script)} must define main(argv)\n")
        sys.exit(2)
    if a.warmup:
        out = os.environ.pop("WHEELBASE_SF_OUT", None)
        fn(list(a.args))
        if out is not None:
            os.environ["WHEELBASE_SF_OUT"] = out
    for _ in range(a.times):
        fn(list(a.args))


if __name__ == "__main__":
    main()
