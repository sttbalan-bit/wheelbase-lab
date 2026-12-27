from bench30 import (competitor,clock,work,check,db,root as old,json,random,os,bind,allow,
                     calibrate,ExitStack,ThreadPoolExecutor,channel,schedule as base_schedule)
from wheelbase.stallfinder.handoff import Once,redirect,Cooldown
from wheelbase.stallfinder.submission import pending_at
from threading import Event
from statistics import median
import time
root=old.parent/"trials31"
modes=("fixed","watch","move","linux")

def schedule(batch,units,variants=modes):
    rng=random.Random(310789+batch)
    blocks=base_schedule(batch+100,units)
    for b in blocks:
        b["order"]=rng.sample(variants,len(variants))
    return blocks

def request(r,pools,socks,mode,margin=1.5):
    timed=mode not in ("fixed","linux")
    start=clock()
    def now():
        return (clock()-start)/1e6
    task=db.work if r["pair"]=="SS" else work
    entered=[None,None]
    sent=[0,0]
    started=[0,0]
    worker=[None,None]
    ready=[Event(),Event()] if mode=="finish" else None
    first=Event() if timed else None
    def perform(i,lane):
        started[i]+=1
        worker[i]=lane
        entered[i]=now()
        if ready:ready[i].set()
        if timed and mode!='finish':
            first.set()
        try:
            return task(r["pair"][i],r["sizes"][i],r["delays"][i],socks[i])
        finally:
            if mode=='finish':
                first.set()
    fs=[None,None]
    jobs=[Once(lambda lane,i=i:perform(i,lane)) for i in range(2)] if mode in ("move","finish") else None
    for i in (r["first"],1-r["first"]):
        sent[i]=now()
        fs[i]=pools[i].submit(jobs[i],i) if jobs else pools[i].submit(perform,i,i)
    idx=alert=submitted=snapshot=None
    outcome="none"
    canceled=False
    if timed:
        if not first.wait(3):
            raise RuntimeError("no entry")
        i=0 if entered[0] is not None else 1
        if entered[1-i] is None:
            due=sent[1-i]+entered[i]-sent[i]+margin
            if due>now():
                first_wait=max(0.,due-now())
                if ready:ready[1-i].wait(first_wait/1000)
                else:time.sleep(first_wait/1000)
        snapshot=entered.copy()
        alert=now()
        idx=pending_at(sent,snapshot,alert,margin)
        if idx is not None:
            outcome="observed"
            if jobs:
                old=fs[idx]
                fs[idx],outcome=redirect(old,jobs[idx],pools[2],pools[idx],idx)
                submitted=now()
                canceled=old.cancelled()
    result=[f.result() for f in fs]
    wait=now()
    assert started==[1,1]
    return dict(wait=wait,sent=sent,entered=entered,worker=worker,started=started,alert=alert,
                snapshot=snapshot,idx=idx,outcome=outcome,canceled=canceled,submitted=submitted),result

