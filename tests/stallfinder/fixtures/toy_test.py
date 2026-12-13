"""Toy target: a first-call trap in `setup` and a launch-bound loop."""
import wheelbase.stallfinder as sf

_first = [True]


def main(argv):
    with sf.session("toy") as s:
        with s.stage("setup"):
            sf._spin(0.030 if _first[0] else 0.002)
            _first[0] = False
        with s.loop("sim", cycles=64, m=1) as lp:
            sf._spin(64 * 50e-6 + (64 / lp.m) * 200e-6)
        s.output(42)
