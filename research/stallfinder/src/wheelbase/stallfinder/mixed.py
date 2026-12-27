"""Use only instrumented compute spans to infer competing CPU work."""
from .pressure import Passive

class ComputeOnly(Passive):
    def observe(self,lanes,records):
        """Pass (start, end, CPU time) in ms for the compute portion only."""
        super().observe(lanes,records)
        if self.remaining==4 and self.avoid in lanes:
            self.remaining=6


class Extended(ComputeOnly):
    """Extend an observed contention event across up to sixteen subsequent pairs."""
    def observe(self,lanes,records):
        super().observe(lanes,records)
        if self.remaining==6 and self.avoid in lanes:
            self.remaining=16


def replay(pairs,hold=6):
    """Validate observed routes and return the next two lane indices."""
    classes={4:Passive,6:ComputeOnly,16:Extended}
    if hold not in classes:
        raise ValueError("hold must be 4, 6 or 16")
    ctrl=classes[hold]()
    steps=[]
    for pair in pairs:
        spans=[]
        for job in pair["jobs"]:
            start,compute,end,cpu=(job[k] for k in ("start","compute_start","end","compute_cpu"))
            if not 0<=start<=compute<=end:
                raise ValueError("expected ordered timestamps")
            spans.append((compute,end,cpu))
        ctrl.observe(pair["lanes"],spans)
        steps.append(dict(avoid=ctrl.avoid,remaining=ctrl.remaining,next_lanes=ctrl.lanes()))
    return dict(dry_run=True,hold=hold,steps=steps,next_lanes=ctrl.lanes())
