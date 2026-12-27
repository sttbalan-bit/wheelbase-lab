"""Check single execution even on queue races and replacement rejection."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event,Lock
from collections import Counter
from wheelbase.stallfinder.handoff import Once,redirect
import json,sys
from bench31 import root

class Reject:
    def __init__(self,pool=None):
        self.pool=pool
    def submit(self,job,lane):
        if self.pool is not None:
            self.pool.submit(job,lane)
        raise RuntimeError("injected rejection")

def stress(n=5000):
    if not __debug__:
        raise RuntimeError("enable assertions")
    calls=Counter()
    outcomes=Counter()
    lock=Lock()
    with ThreadPoolExecutor(1) as home,ThreadPoolExecutor(1) as spare:
        for i in range(n):
            kind=i%5
            ready,release=Event(),Event()
            def barrier(ready=ready,release=release):
                ready.set()
                if not release.wait(3):
                    raise TimeoutError("stress barrier")
            def fn(lane,key=i,kind=kind,barrier=barrier):
                with lock:
                    calls[key]+=1
                if kind==1:
                    barrier()
                return key,lane
            if kind!=1:
                block=home.submit(barrier)
                assert ready.wait(3)
            job=Once(fn)
            original=home.submit(job,1)
            try:
                if kind==1:
                    assert ready.wait(3)
                if kind==2:
                    release.set()
                executor=Reject() if kind==3 else Reject(spare) if kind==4 else spare
                result,status=redirect(original,job,executor,home,1)
            finally:
                release.set()
            value,lane=result.result(timeout=3)
            assert value==i and lane in (1,2)
            if kind!=1:
                block.result(timeout=3)
            if kind==0:
                assert status=="moved" and lane==2
            if kind==1:
                assert status=="running" and lane==1
            if kind==3:
                assert status=="fallback" and lane==1
            if kind==4:
                assert status=="fallback"
            assert original.cancelled()==(status!="running")
            outcomes[status]+=1
    assert len(calls)==n and all(v==1 for v in calls.values())
    return dict(tasks=n,outcomes=dict(outcomes),missing=n-len(calls),duplicates=sum(calls.values())-len(calls))

if __name__=="__main__":
    result=stress()
    if "--save" in sys.argv:
        (root/"stress.json").write_text(json.dumps(result,indent=2))
    print(result)
