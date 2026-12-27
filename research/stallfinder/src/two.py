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
    for b in blocks:
        b["seq"]=[(b["seq"][0]+i)%2 for i in range(len(b["seq"]))]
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
    first=Event() if timed else None
    def perform(i,lane):
        started[i]+=1
        worker[i]=lane
        entered[i]=now()
        if timed:
            first.set()
        return task(r["pair"][i],r["sizes"][i],r["delays"][i],socks[i])
    fs=[None,None]
    jobs=[Once(lambda lane,i=i:perform(i,lane)) for i in range(2)] if mode=="move" else None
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
                time.sleep(first_wait/1000)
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

def runblock(b,mode,pools,cpus,socks,runner=request):
    pool=pools["linux" if mode=="linux" else "pinned"]
    events=[]
    outputs=[]
    control=Cooldown() if mode=="cool" else None
    with competitor(cpus[b["seq"][0]]) as (pid,count):
        first=count.value
        origin=clock()
        cpu=time.process_time_ns()
        for j,r in enumerate(b["rows"]):
            if j and j%b["pace"]==0:
                target=cpus[b["seq"][j//b["pace"]]]
                os.sched_setaffinity(pid,{target})
                assert os.sched_getaffinity(pid)=={target}
            if control is None:
                record,values=runner(r,pool,socks,mode)
            else:
                order=control.order.copy()
                record,values=runner(r,[pool[k] for k in order],socks,"move")
                record["order"]=order
                control.finish(record["idx"],record["outcome"])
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

def main(batches=(0,1),variants=modes,runner=request):
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:2]
    if len(cpus)!=2:
        raise RuntimeError("need 2 CPUs")
    with ExitStack() as stack:
        socks=[stack.enter_context(channel()) for _ in range(2)]
        pools={k:[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(n)] for k,n in (("pinned",3),("linux",2))}
        for p,c in zip(pools["pinned"],cpus):
            p.submit(bind,c).result()
        pools["pinned"][2].submit(allow,cpus).result()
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
        for batch in batches:
            blocks=schedule(batch,units,variants)
            for i,b in enumerate(blocks):
                b["runs"]={m:runblock(b,m,pools,cpus,socks,runner) for m in b["order"]}
                print(batch,i,flush=True)
            (root/f"batch{batch}.json").write_text(json.dumps(dict(cpus=cpus,units=units,blocks=blocks)))
if __name__=="__main__":
    main()
