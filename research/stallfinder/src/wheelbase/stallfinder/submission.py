"""Separate dispatch delay from the gap between two submission calls."""
import math
from .hybrid import StartAware

def delays(submitted,entered):
    if len(submitted)!=2 or len(entered)!=2:
        raise ValueError("provide two submissions and two entries")
    for s,e in zip(submitted,entered):
        if not (math.isfinite(s) and math.isfinite(e) and 0<=s<=e):
            raise ValueError("invalid submission or entry")
    return [e-s for s,e in zip(submitted,entered)]

def signal(values):
    return values.index(max(values)) if abs(values[1]-values[0])>=1.5 else None

class Submission(StartAware):
    def observe_pair(self,lanes,records,submitted,entered,counters=None):
        lag=delays(submitted,entered)
        if any(t>r[0] for t,r in zip(entered,records)):
            raise ValueError("worker must enter before computation")
        return self.update_pair(lanes,records,lag,counters)

def inspect_pair(row):
    entered=row["entered"]
    lag=delays(row["submitted"],entered)
    return dict(delay_ms=lag,raw_candidate=signal(entered),corrected_candidate=signal(lag))


def pending_at(submitted,visible,now,margin=1.5):
    """Only entry events already observed at now are allowed. None means pending."""
    if len(submitted)!=2 or len(visible)!=2 or not math.isfinite(now) or not math.isfinite(margin) or margin<=0:
        raise ValueError("invalid snapshot")
    for s,e in zip(submitted,visible):
        if not math.isfinite(s) or not 0<=s<=now:
            raise ValueError("unsubmitted job")
        if e is not None and not (math.isfinite(e) and s<=e<=now):
            raise ValueError("entry is outside the snapshot")
    if visible.count(None)!=1:
        return None
    i=visible.index(None)
    other=1-i
    if now-submitted[i] >= visible[other]-submitted[other]+margin:
        return i
    return None
