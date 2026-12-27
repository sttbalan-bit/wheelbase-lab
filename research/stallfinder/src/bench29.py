from pathlib import Path
from bench27 import (mp,background,contextmanager,time,bind,allow,calibrate,channel,work,
                     clock,check,ExitStack,ThreadPoolExecutor,json,os,random,previous)
from wheelbase.stallfinder.moving import Adaptive
from wheelbase.stallfinder.mixed import Extended
from wheelbase.stallfinder.pressure import parse
root=previous.parent/"trials29"
from wheelbase.stallfinder.moving import History
from wheelbase.stallfinder.hybrid import Hybrid
policies=("linux","phase27","adaptive","history","hybrid")

@contextmanager
def competitor(cpu):
    ctx=mp.get_context("spawn")
    ready,stop=ctx.Event(),ctx.Event()
    counter=ctx.Value("Q",0)
    proc=ctx.Process(target=background,args=(cpu,ready,stop,counter))
    proc.start()
    try:
        if not ready.wait(8):
            raise RuntimeError("competitor startup")
        time.sleep(.015)
        yield proc.pid,counter
        if not proc.is_alive():
            raise RuntimeError("background stopped")
    finally:
        stop.set()
        proc.join(2)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        if proc.exitcode:
            raise RuntimeError("background failure")

def schedule(batch,units,modes=policies):
    rng=random.Random(290123+batch)
    blocks=[]
    for pace in (4,8,12):
        for cycle in range(4):
            seq=[]
            for i in range(24//pace):
                seq.append(rng.choice([k for k in range(3) if not seq or k!=seq[-1]]))
            rows=[]
            for _ in range(24):
                delay=[0,0]
                delay[rng.randrange(2)]=rng.choice((3,4,5))
                pair=rng.choice(("BL","LB","BB","LL"))
                sizes=[int(units[k]*rng.uniform(5.3,7.6)*(.69 if d else 1)) for k,d in zip(pair,delay)]
                rows.append(dict(pair=pair,sizes=sizes,delays=delay))
            blocks.append(dict(pace=pace,seq=seq,rows=rows,order=rng.sample(modes,len(modes))))
    rng.shuffle(blocks)
    return blocks

def runblock(b,m,pools,cpus,socks,classes):
    ctrl=None if m=="linux" else classes[m]()
    pool=pools["linux" if ctrl is None else "pinned"]
    events=[]
    outputs=[]
    with competitor(cpus[b["seq"][0]]) as (pid,count):
        first=count.value
        origin=clock()
        for j,r in enumerate(b["rows"]):
            if j and j%b["pace"]==0:
                cpu=cpus[b["seq"][j//b["pace"]]]
                os.sched_setaffinity(pid,{cpu})
                assert os.sched_getaffinity(pid)=={cpu}
            start=clock()
            lanes=ctrl.lanes() if ctrl else [0,1]
            fs=[pool[l].submit(work,k,n,d,s) for l,k,n,d,s in zip(lanes,r["pair"],r["sizes"],r["delays"],socks)]
            results=[f.result() for f in fs]
            rec=[[(a-start)/1e6,(c-start)/1e6,(e-start)/1e6,v/1e6,u/1e6] for (a,c,e,v,u),_ in results]
            spans=[(c,e,u) for a,c,e,v,u in rec]
            counters=None
            state=None
            if m=="phase27":
                ctrl.observe(lanes,spans)
            elif ctrl:
                if m=="adaptive" or (isinstance(ctrl,Hybrid) and ctrl.needs_sample()):
                    counters=parse(Path("/proc/stat").read_text(),cpus)
                if m=="entry":
                    state=ctrl.update_pair(lanes,spans,[v[0] for v in rec],counters)
                else:
                    state=ctrl.update(lanes,spans,counters)
            events.append(dict(wait=(clock()-start)/1e6,lanes=lanes,records=rec,counters=counters,state=state))
            outputs.append(results)
        elapsed=(clock()-origin)/1e6
        last=count.value
    for r,values in zip(b["rows"],outputs):
        for k,n,(_,v) in zip(r["pair"],r["sizes"],values):
            check(k,n,v)
    return dict(elapsed=elapsed,first=first,last=last,events=events,verified=2*len(outputs))

def main(batches=(0,1),modes=policies,classes=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if classes is None:
        classes={"phase27":Extended,"adaptive":Adaptive,"history":History,"hybrid":Hybrid}
    cpus=sorted(os.sched_getaffinity(0))[:3]
    if len(cpus)!=3:
        raise RuntimeError("three logical CPUs required")
    with ExitStack() as stack:
        socks=[stack.enter_context(channel()) for _ in range(2)]
        pools={k:[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(n)] for k,n in (("pinned",3),("linux",2))}
        for p,c in zip(pools["pinned"],cpus):
            p.submit(bind,c).result()
        for p in pools["linux"]:
            p.submit(allow,cpus).result()
        units=calibrate(pools["pinned"])
        calibrate(pools["linux"])
        for batch in batches:
            blocks=schedule(batch,units,modes)
            for i,b in enumerate(blocks):
                b["runs"]={m:runblock(b,m,pools,cpus,socks,classes) for m in b["order"]}
                print(batch,i,flush=True)
            (root/f"batch{batch}.json").write_text(json.dumps(dict(cpus=cpus,units=units,blocks=blocks)))
if __name__=="__main__":
    main()
