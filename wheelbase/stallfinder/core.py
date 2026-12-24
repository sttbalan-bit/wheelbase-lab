"""Core stage/loop timer with GPU sync, overhead calibration, and env-var plan hooks."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator


def _spin(seconds: float) -> None:
    """Busy-wait for `seconds` using perf_counter (for deterministic timing tests)."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def _calibrate_overhead(samples: int = 200) -> float:
    """Median cost (seconds) of an empty stage enter/exit pair."""
    stack: list[str] = []
    stages: dict[str, dict[str, Any]] = {}
    times: list[float] = []
    pc = time.perf_counter
    for _ in range(samples):
        t_outer = pc()
        path = "/".join((*stack, "_cal")) if stack else "_cal"
        stack.append("_cal")
        t0 = pc()
        dt = pc() - t0
        stack.pop()
        entry = stages.get(path)
        if entry is None:
            stages[path] = {"seconds": dt, "count": 1}
        else:
            entry["seconds"] += dt
            entry["count"] += 1
        times.append(pc() - t_outer)
    return statistics.median(times)


def _resolve_sync(device: str, sync: Callable[[], None] | None) -> Callable[[], None] | None:
    if sync is not None:
        return sync
    if device == "cuda":
        try:
            import torch  # type: ignore
        except Exception as exc:
            raise RuntimeError("stallfinder: device='cuda' needs torch with CUDA") from exc
        if torch is None or not getattr(torch, "cuda", None) or not torch.cuda.is_available():
            raise RuntimeError("stallfinder: device='cuda' needs torch with CUDA")
        return torch.cuda.synchronize
    return None


def _digest_value(value: Any) -> str:
    """Stable SHA-256 hex digest for tensors or general Python values."""
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        raw = value.detach().cpu().numpy().tobytes()
    else:
        raw = repr(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class Loop:
    name: str
    cycles: int
    m: int


class Session:
    """Context manager recording stage timings, launch-driven loops, marks, and output digest."""

    def __init__(
        self,
        name: str,
        device: str = "cpu",
        sync: Callable[[], None] | None = None,
    ) -> None:
        self.name = name
        self.device = device
        self._user_sync = sync
        self._sync: Callable[[], None] | None = None
        self._plan: dict[str, Any] = {}
        self._stack: list[str] = []
        self._stages: dict[str, dict[str, Any]] = {}
        self._loops: dict[str, dict[str, Any]] = {}
        self._marks: dict[str, float] = {}
        self._output_digest: str | None = None
        self._failed: bool = False
        self._overhead_s: float = 0.0
        self._sync_count: int = 0
        self._t0: float = 0.0
        self._wall_s: float = 0.0

    def _do_sync(self) -> None:
        if self._sync is not None:
            self._sync()
            self._sync_count += 1

    def __enter__(self) -> Session:
        self._sync = _resolve_sync(self.device, self._user_sync)
        plan_env = os.environ.get("WHEELBASE_SF_PLAN")
        if plan_env:
            self._plan = json.loads(plan_env)
        else:
            self._plan = {}
        self._overhead_s = _calibrate_overhead(200)
        self._do_sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is not None:
            self._failed = True
        self._do_sync()
        self._wall_s = time.perf_counter() - self._t0
        out_path = os.environ.get("WHEELBASE_SF_OUT")
        if out_path:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(self.result()) + "\n")
        return False

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        path = "/".join((*self._stack, name)) if self._stack else name
        self._stack.append(name)
        self._do_sync()
        t0 = time.perf_counter()
        try:
            yield
        except BaseException:
            self._failed = True
            raise
        finally:
            self._do_sync()
            dt = time.perf_counter() - t0
            self._stack.pop()
            entry = self._stages.get(path)
            if entry is None:
                self._stages[path] = {"seconds": dt, "count": 1}
            else:
                entry["seconds"] += dt
                entry["count"] += 1

    @contextmanager
    def loop(self, name: str, cycles: int, m: int) -> Iterator[Loop]:
        overrides = self._plan.get("loop_m", {}) if isinstance(self._plan, dict) else {}
        m_eff = int(overrides.get(name, m))
        lp = Loop(name=name, cycles=int(cycles), m=m_eff)
        path = "/".join((*self._stack, name)) if self._stack else name
        self._stack.append(name)
        self._do_sync()
        t0 = time.perf_counter()
        try:
            yield lp
        except BaseException:
            self._failed = True
            raise
        finally:
            self._do_sync()
            dt = time.perf_counter() - t0
            self._stack.pop()
            entry = self._stages.get(path)
            if entry is None:
                self._stages[path] = {"seconds": dt, "count": 1}
            else:
                entry["seconds"] += dt
                entry["count"] += 1
            prev = self._loops.get(name)
            if prev is None:
                self._loops[name] = {"cycles": int(cycles), "m": m_eff, "seconds": dt}
            else:
                prev["cycles"] += int(cycles)
                prev["m"] = m_eff
                prev["seconds"] += dt

    def mark(self, name: str) -> None:
        self._do_sync()
        self._marks[name] = time.perf_counter() - self._t0

    def output(self, value: Any) -> None:
        self._output_digest = _digest_value(value)

    def result(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": self.device,
            "wall_s": self._wall_s,
            "failed": self._failed,
            "overhead_s": self._overhead_s,
            "sync_count": self._sync_count,
            "stages": {k: dict(v) for k, v in self._stages.items()},
            "loops": {k: dict(v) for k, v in self._loops.items()},
            "marks": dict(self._marks),
            "output_digest": self._output_digest,
        }


def session(
    name: str,
    device: str = "cpu",
    sync: Callable[[], None] | None = None,
) -> Session:
    """Create a stallfinder timing Session context manager."""
    return Session(name=name, device=device, sync=sync)
