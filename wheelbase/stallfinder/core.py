"""Stage timer for finding where a test's time goes. stdlib only; torch optional (cuda)."""
import hashlib
import json
import os
import statistics
import time
from contextlib import contextmanager

_now = time.perf_counter


def _spin(seconds):
    end = _now() + seconds
    while _now() < end:
        pass


class Loop:
    def __init__(self, m):
        self.m = m


class Session:
    def __init__(self, name, device="cpu", sync=None):
        self.name, self.device = name, device
        if device == "cuda" and sync is None:
            try:
                import torch
                if not torch.cuda.is_available():
                    raise ImportError
                sync = torch.cuda.synchronize
            except ImportError:
                raise RuntimeError("stallfinder: device='cuda' needs torch with CUDA") from None
        self._user_sync = sync
        self._stack, self._stages, self._loops, self._marks = [], {}, {}, {}
        self._sync_count, self._failed, self._digest = 0, False, None
        self._overhead, self._t0, self._wall = 0.0, 0.0, 0.0

    def _sync(self):
        if self._user_sync:
            self._user_sync()
            self._sync_count += 1

    @contextmanager
    def stage(self, name):
        self._stack.append(name)
        path = "/".join(self._stack)
        self._sync()
        t = _now()
        try:
            yield
        finally:
            self._sync()
            d = _now() - t
            st = self._stages.setdefault(path, {"seconds": 0.0, "count": 0})
            st["seconds"] += d
            st["count"] += 1
            self._stack.pop()
            self._last = d

    @contextmanager
    def loop(self, name, cycles, m):
        plan = json.loads(os.environ.get("WHEELBASE_SF_PLAN") or "{}")
        lp = Loop(int(plan.get("loop_m", {}).get(name, m)))
        with self.stage(name):
            yield lp
        # shortcut: seconds is the last run of this loop; repeated loops of one name overwrite
        self._loops[name] = {"cycles": cycles, "m": lp.m, "seconds": self._last}

    def mark(self, name):
        self._marks[name] = _now() - self._t0

    def output(self, value):
        if hasattr(value, "detach"):
            b = value.detach().cpu().numpy().tobytes()
        else:
            b = repr(value).encode()
        self._digest = hashlib.sha256(b).hexdigest()

    def __enter__(self):
        sync, self._user_sync = self._user_sync, None  # measure pure timer cost
        samples = []
        for _ in range(200):
            a = _now()
            with self.stage("_"):
                pass
            samples.append(_now() - a)
        self._overhead = statistics.median(samples)
        self._stages.clear()
        self._user_sync, self._sync_count = sync, 0
        self._sync()
        self._t0 = _now()
        return self

    def __exit__(self, et, ev, tb):
        self._sync()
        self._wall = _now() - self._t0
        self._failed = et is not None
        out = os.environ.get("WHEELBASE_SF_OUT")
        if out:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.result()) + "\n")
        return False

    def result(self):
        return {
            "name": self.name, "device": self.device, "wall_s": self._wall,
            "failed": self._failed, "overhead_s": self._overhead,
            "sync_count": self._sync_count,
            "stages": {k: dict(v) for k, v in self._stages.items()},
            "loops": {k: dict(v) for k, v in self._loops.items()},
            "marks": dict(self._marks), "output_digest": self._digest,
        }


def session(name, device="cpu", sync=None):
    return Session(name, device, sync)
