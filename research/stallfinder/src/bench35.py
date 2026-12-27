from passive34 import Passive
from bench30 import (competitor,clock,work,check,db,json,os,bind,allow,
                     calibrate,ExitStack,ThreadPoolExecutor,channel)
from wheelbase.stallfinder.handoff import Cooldown
from statistics import median
import time

from request35 import request
from bench31 import schedule as three
import random
from two import schedule as two
from stress31 import stress
from pathlib import Path
root=Path("trials35")
modes=("A","B","learn","signal","watch","shadow")
def schedule(batch,units,n):
    blocks=(three if n==3 else two)(batch,units,modes)
    rng=random.Random(35777+batch)
    for domain in ('sales','compression'):
        names=rng.sample(modes,6)
        group=[b for b in blocks if b['domain']==domain]
        for b,offset in zip(group,rng.sample(range(6),6)):
            b['order']=[names[(i+offset)%6] for i in (0,1,5,2,4,3)]
    return blocks

def runblock(b,mode,pools,cpus,socks,learner=None):
    pool=pools["linux" if mode!="fixed" else "pinned"]
    events=[]
    outputs=[]


    with competitor(cpus[b["seq"][0]]) as (pid,count):
        first=count.value
        origin=clock()
        cpu=time.process_time_ns()
        for j,r in enumerate(b["rows"]):
            if j and j%b["pace"]==0:
                target=cpus[b["seq"][j//b["pace"]]]
                os.sched_setaffinity(pid,{target})
                assert os.sched_getaffinity(pid)=={target}
            begin=clock()
            decision=learner.choose() if learner else None
            action=decision['action'] if mode=='shadow' else ('linux' if mode in ('A','B','learn') else mode)
            record,values=request(r,pool,socks,action,decision['margin'] if learner else 1.5)
            if learner:
                learner.observe(record)
                record['decision']=decision
            record['total']=(clock()-begin)/1e6
            events.append(record)
            outputs.append(values)
        used=(time.process_time_ns()-cpu)/1e6
        elapsed=(clock()-origin)/1e6
        last=count.value
    for r,values in zip(b["rows"],outputs):
        for k,n,(_,v) in zip(r["pair"],r["sizes"],values):
            if k=="S":
                assert v==db.reference(n)
            else:
                check(k,n,v)
    return dict(elapsed=elapsed,cpu=used,first=first,last=last,events=events,verified=2*len(outputs))

def limits(blocks):
    result={}
    for domain in ("sales","compression"):
        times=sorted(x["total"] for b in blocks if b["domain"]==domain for x in b["runs"]["fixed"]["events"])
        assert len(times)==48
        result[domain]=times[35]
    return result

def main():
    cpus=sorted(os.sched_getaffinity(0))[:3]
    n=len(cpus)
    if n<2:
        raise RuntimeError("Need at least two Linux logical CPUs")
    with ExitStack() as stack:
        socks=[stack.enter_context(channel()) for _ in range(2)]
        pools={k:[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(n)] for k,n in (("pinned",3),("linux",3))}
        for p,c in zip(pools["pinned"],cpus):
            p.submit(bind,c).result()
        if n==2: pools["pinned"][2].submit(allow,cpus).result()
        for p in pools["linux"]:
            p.submit(allow,cpus).result()
        units=calibrate(pools["pinned"])
        calibrate(pools["linux"])
        costs=[]
        for p in pools["linux"]+pools["pinned"]:
            p.submit(db.prepare).result()
            for _ in range(5):
                (_,a,e,_,_),result=p.submit(db.work,"S",24000,0,None).result()
                assert result==db.reference(24000)
                costs.append((e-a)/1e6)
        units["S"]=min(12500,24000/median(costs))
        print(units,flush=True)
        calibration=[b for b in schedule(3500,units,n) if b['pace']==8]
        for b in calibration:
            b['runs']={'fixed':runblock(b,'fixed',pools,cpus,socks)}
        thresholds=limits(calibration)
        print("Frozen limits in ms",thresholds,flush=True)
        data=dict(units=units,cpus=cpus,calibration=calibration,limits=thresholds,batches={})
        learners={(m,k):Passive(t,n,True) for k,t in thresholds.items() for m in ('shadow','learn')}
        for batch in (3501,3502):
            blocks=schedule(batch,units,n)
            for i,b in enumerate(blocks):
                b['runs']={m:runblock(b,m,pools,cpus,socks,learners.get((m,b['domain']))) for m in b['order']}
                print(batch,i+1,flush=True)
            data['batches'][str(batch)]=blocks
            (root/'raw.json').write_text(json.dumps(data))

if __name__=='__main__':
    if not __debug__:raise RuntimeError("Assertions required")
    root.mkdir()
    print(stress(),flush=True)
    main()
    import score35
    result=score35.audit()
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
