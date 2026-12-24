"""Synthetic fixture script with a first-call setup trap and a launch-cost loop."""

from __future__ import annotations

import wheelbase.stallfinder as sf
from wheelbase.stallfinder.core import _spin

_FIRST_CALL = True


def main(argv: list[str] | None = None) -> None:
    global _FIRST_CALL
    ignore_m = bool(argv and "--ignore-m" in argv)
    with sf.session("toy_test") as s:
        with s.stage("setup"):
            _spin(0.030 if _FIRST_CALL else 0.002)
            _FIRST_CALL = False
        with s.loop("sim", cycles=64, m=64) as lp:
            m_eff = 64 if ignore_m else lp.m
            _spin(64 * 50e-6 + (64 / m_eff) * 200e-6)
        s.output(42)


if __name__ == "__main__":
    main()
