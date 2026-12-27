"""Single coordinator, private futures and thread executors in one process."""
from concurrent.futures import Future
from threading import Lock

class Once:
    """One invocation per object including when a submit raises after enqueue."""
    def __init__(self,fn):
        self.fn=fn
        self.lock=Lock()
        self.claimed=False
        self.result=Future()

    def __call__(self,*args):
        with self.lock:
            owner=not self.claimed
            self.claimed=True
        if owner:
            try:
                value=self.fn(*args)
            except BaseException as err:
                self.result.set_exception(err)
                raise
            self.result.set_result(value)
        return self.result.result()

def redirect(original,job,spare,home,home_lane=0):
    """Only the coordinator owns original. job is the same Once in both queues."""
    if not isinstance(job,Once):
        raise TypeError("expected a guarded job")
    if not original.cancel():
        return original,"running"
    try:
        return spare.submit(job,2),"moved"
    except Exception:
        # The spare may already have accepted the job. Share the guard on fallback.
        return home.submit(job,home_lane),"fallback"


class Cooldown:
    """Map two preferred worker slots and one spare to three thread executors."""
    def __init__(self):
        self.order=[0,1,2]
        self.remaining=0

    def finish(self,slot,outcome):
        if outcome=="moved":
            if slot not in (0,1):
                raise ValueError("invalid slot")
            self.order[slot],self.order[2]=self.order[2],self.order[slot]
            self.remaining=4
        elif self.remaining:
            self.remaining-=1
            if self.remaining==0:
                self.order=[0,1,2]


def replay(events):
    """Inspect recorded outcomes only. No cancellation or submission is performed."""
    ctrl=Cooldown()
    steps=[]
    for event in events:
        outcome=event["outcome"]
        slot=event.get("slot")
        if outcome not in ("none","running","moved","fallback"):
            raise ValueError("unknown handoff outcome")
        if outcome=="none":
            if slot is not None:
                raise ValueError("no candidate expected")
        elif type(slot) is not int or slot not in (0,1):
            raise ValueError("expected candidate 0 or 1")
        canceled=event["canceled"]
        if type(canceled) is not bool or canceled!=(outcome in ("moved","fallback")):
            raise ValueError("inconsistent cancellation")
        before=ctrl.order.copy()
        ctrl.finish(slot,outcome)
        steps.append(dict(order=before,outcome=outcome,remaining=ctrl.remaining,next_order=ctrl.order.copy()))
    return dict(dry_run=True,steps=steps,next_order=ctrl.order)
