from bench29 import (competitor,work,bind,allow,ExitStack,channel,ThreadPoolExecutor,
    os,random,json,calibrate,clock,check,parse,Path,Extended)
from wheelbase.stallfinder.submission import Submission,StartAware
from statistics import median
import sales30 as db

root=Path("trials30")
policies=("linux","phase27","entry","relative")
classes={"phase27":Extended,"entry":StartAware,"relative":Submission}

def schedule(batch,units):
    rng=random.Random(300110+batch)
    blocks=[]
    for pace in (4,8,12):
        for domain in ("compression","sales"):
            for cycle in range(2):
                seq=[]
                for _ in range(24//pace):
                    seq.append(rng.choice([i for i in range(3) if not seq or i!=seq[-1]]))
                rows=[]
                for first in rng.sample([0,1]*12,24):
                    delay=[0,0]
                    delay[rng.randrange(2)]=rng.choice((3,4,5))
                    pair="SS" if domain=="sales" else rng.choice(("BL","LB","BB","LL"))
                    sizes=[int(units[k]*rng.uniform(5.3,7.6)*(.69 if d else 1)) for k,d in zip(pair,delay)]
                    rows.append(dict(pair=pair,sizes=sizes,delays=delay,first=first))
                blocks.append(dict(domain=domain,pace=pace,seq=seq,rows=rows,order=rng.sample(policies,4)))
    rng.shuffle(blocks)
    return blocks

def runblock(b,m,pools,cpus,socks):
    ctrl=None if m=="linux" else classes[m]()
    pool=pools["linux" if ctrl is None else "pinned"]
    events=[]
    outputs=[]
    task=db.work if b["domain"]=="sales" else work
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
            fs=[None,None]
            sent=[0.,0.]
            for i in (r["first"],1-r["first"]):
                p=pool[lanes[i]]
                args=r["pair"][i],r["sizes"][i],r["delays"][i],socks[i]
                sent[i]=(clock()-start)/1e6
                fs[i]=p.submit(task,*args)
            values=[f.result() for f in fs]
            rec=[[(a-start)/1e6,(c-start)/1e6,(e-start)/1e6,v/1e6,u/1e6] for (a,c,e,v,u),_ in values]
            spans=[(c,e,u) for a,c,e,v,u in rec]
            entered=[x[0] for x in rec]
            counters=state=None
            if m=="phase27":
                ctrl.observe(lanes,spans)
            elif ctrl:
                if ctrl.needs_sample():
                    counters=parse(Path("/proc/stat").read_text(),cpus)
                if m=="relative":
                    state=ctrl.observe_pair(lanes,spans,sent,entered,counters)
                else:
                    state=ctrl.update_pair(lanes,spans,entered,counters)
            events.append(dict(wait=(clock()-start)/1e6,lanes=lanes,records=rec,submitted=sent,counters=counters,state=state))
            outputs.append(values)
        elapsed=(clock()-origin)/1e6
        last=count.value
    for r,values in zip(b["rows"],outputs):
        for k,n,(_,v) in zip(r["pair"],r["sizes"],values):
            if k=="S":
                assert v==db.reference(n)
            else:
                check(k,n,v)
    return dict(elapsed=elapsed,first=first,last=last,events=events,verified=2*len(outputs))

def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:3]
    if len(cpus)!=3:
        raise RuntimeError("need three logical CPUs")
    with ExitStack() as stack:
        socks=[stack.enter_context(channel()) for _ in range(2)]
        pools={k:[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(n)] for k,n in (("pinned",3),("linux",2))}
        for p,c in zip(pools["pinned"],cpus):
            p.submit(bind,c).result()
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
        for batch in (0,1):
            blocks=schedule(batch,units)
            for i,b in enumerate(blocks):
                b["runs"]={m:runblock(b,m,pools,cpus,socks) for m in b["order"]}
                print(batch,i,flush=True)
            (root/f"batch{batch}.json").write_text(json.dumps(dict(cpus=cpus,units=units,blocks=blocks)))
if __name__=="__main__":
    main()
