"""Whole-test stall finder: stage timing, cold/warm split, and verified M sweeps."""

from .core import Loop, Session, _spin, session
from .fit import amdahl, fit_launch_cost, fix_ceiling, predict_per_cycle, recommend_m
from .report import summarize, to_markdown
from .runner import run
from .selfcheck import selfcheck

__all__ = [
    "Loop",
    "Session",
    "_spin",
    "amdahl",
    "fit_launch_cost",
    "fix_ceiling",
    "predict_per_cycle",
    "recommend_m",
    "run",
    "selfcheck",
    "session",
    "summarize",
    "to_markdown",
]
