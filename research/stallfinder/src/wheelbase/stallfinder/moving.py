"""Avoidance with a renewable expiry and a passive compute-only trigger."""
from .pressure import Passive

class Adaptive(Passive):
    def __init__(self):
        super().__init__()
        self.horizon=6
        self.base=None
        self.age=0

    def update(self,lanes,records,counters):
        if len(counters)!=3 or any(type(a)!=int or type(b)!=int or not 0<=b<=a for a,b in counters):
            raise ValueError("invalid total/idle counters")
        old=self.avoid
        ttl=self.remaining
        super().observe(lanes,records)
        if self.avoid is not None and self.avoid in lanes:
            if old is not None:
                self.horizon=max(3,min(16,round((self.horizon+self.age+1)/2)))
            self.age=0
            self.remaining=self.horizon
            self.base=counters[self.avoid]
            return "move" if old is not None else "detect"
        if old is None:
            return "normal"
        self.age+=1
        a,b=counters[old]
        n=a-self.base[0]
        idle=b-self.base[1]
        if n>=2 and 0<=idle<=n:
            self.base=(a,b)
            if idle/n>=.5:
                self.horizon=max(3,round((self.horizon+self.age)/2))
                self.avoid,self.remaining=None,0
                return "release"
            if ttl<=2:
                self.horizon=min(16,self.horizon+2)
                self.avoid,self.remaining=old,self.horizon
                return "renew"
        return "hold" if self.avoid is not None else "expire"


class History(Passive):
    """Estimate persistence from the interval between new contention signals."""
    def __init__(self):
        super().__init__()
        self.horizon=8
        self.age=0

    def update(self,lanes,records,counters=None):
        old=self.avoid
        super().observe(lanes,records)
        if self.avoid is not None and self.avoid in lanes:
            if old is not None:
                self.horizon=max(4,min(16,round(.5*(self.horizon+self.age+1))))
            elif self.age:
                self.horizon=min(16,self.horizon+3)
            self.age=0
            self.remaining=self.horizon
            return "move" if old is not None else "detect"
        self.age+=1
        if self.avoid is not None:
            return "hold"
        return "expire" if old is not None else "normal"


def replay(pairs,mode="history"):
    if mode not in ("adaptive","history"):
        raise ValueError("unknown controller")
    ctrl=Adaptive() if mode=="adaptive" else History()
    steps=[]
    for p in pairs:
        state=ctrl.update(p["lanes"],p["spans"],p.get("counters",[]))
        steps.append(dict(event=state,next_lanes=ctrl.lanes(),remaining=ctrl.remaining,horizon=ctrl.horizon))
    return dict(dry_run=True,mode=mode,steps=steps,next_lanes=ctrl.lanes())
