"""Hybrid placement for two independent tasks on three candidate workers."""
from .mixed import Extended
import math

class Hybrid(Extended):
    def __init__(self):
        super().__init__()
        self.age=0
        self.checking=False
        self.base=None

    def needs_sample(self):
        return self.checking

    def update(self,lanes,records,counters=None):
        if self.needs_sample():
            if counters is None or len(counters)!=3 or any(type(a)!=int or type(b)!=int or not 0<=b<=a for a,b in counters):
                raise ValueError("three total/idle counters required in checking mode")
        elif counters is not None:
            raise ValueError("unexpected sample")
        old=self.avoid
        super().observe(lanes,records)
        if self.avoid in lanes:
            loss=[max(0.,1-u/(e-s)) if e-s>=2 else 0. for s,e,u in records]
            rapid=old is not None and self.age<5
            self.checking=rapid or max(loss)-min(loss)<.35
            self.base=None
            self.age=0
            return "check" if self.checking else "long"
        self.age+=1
        if self.avoid is None:
            self.checking=False
            self.base=None
            return "expire" if old is not None else "normal"
        if self.checking:
            pair=counters[self.avoid]
            if self.base is None:
                self.base=tuple(pair)
            else:
                ticks=pair[0]-self.base[0]
                idle=pair[1]-self.base[1]
                if ticks>=2 and 0<=idle<=ticks:
                    self.base=None
                    self.checking=False
                    if idle/ticks>=.5:
                        self.avoid=None
                        self.remaining=0
                        return "release"
                    self.remaining=16
                    return "confirm"
        return "hold"


def replay(pairs,controller=Hybrid):
    ctrl=controller()
    steps=[]
    for row in pairs:
        if isinstance(ctrl,StartAware):
            state=ctrl.update_pair(row["lanes"],row["spans"],row["starts"],row.get("counters"))
        else:
            state=ctrl.update(row["lanes"],row["spans"],row.get("counters"))
        steps.append(dict(event=state,next_lanes=ctrl.lanes(),remaining=ctrl.remaining,
                          sample_after_next_pair=ctrl.needs_sample()))
    return dict(dry_run=True,steps=steps,next_lanes=ctrl.lanes())


class StartAware(Hybrid):
    """Treat a large difference in worker entry times as provisional evidence."""
    def update_pair(self,lanes,records,starts,counters=None):
        if len(starts)!=2 or any(not math.isfinite(t) or t<0 for t in starts):
            raise ValueError("two nonnegative worker entry times required")
        if any(t>r[0] for t,r in zip(starts,records)):
            raise ValueError("entry after compute start")
        state=super().update(lanes,records,counters)
        if state in ("long","check"):
            return state
        if abs(starts[0]-starts[1])>=1.5:
            self.avoid=lanes[starts.index(max(starts))]
            self.remaining=6
            self.checking=True
            self.base=None
            self.age=0
            return "entry"
        return state
