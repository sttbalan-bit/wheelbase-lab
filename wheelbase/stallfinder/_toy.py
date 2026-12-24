"""Toy target for selfcheck (packaged so it works when installed).

No args: first-call trap in `setup` plus a launch-bound loop (N_rec = 4).
Arg "shares": three spin stages of 60/30/10 ms.
"""
import wheelbase.stallfinder as sf

_first = [True]


def main(argv):
    with sf.session("toy") as s:
        if argv == ["shares"]:
            for n, ms in (("a", 60), ("b", 30), ("c", 10)):
                with s.stage(n):
                    sf._spin(ms / 1000)
            return
        with s.stage("setup"):
            sf._spin(0.030 if _first[0] else 0.002)
            _first[0] = False
        with s.loop("sim", cycles=64, m=1) as lp:
            sf._spin(64 * 50e-6 + (64 / lp.m) * 200e-6)
        s.output(42)
