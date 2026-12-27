from bench26 import (root,raw,worker,clock,check,calibrate,ThreadPoolExecutor,ExitStack,
                     bind,competitor,os,random,json,sys)
from wheelbase.stallfinder.pressure import Passive
from time import thread_time_ns

policies=("fixed","rotate","passive")
def schedule2(batch,units):
    rng=random.Random(261000+batch)
    blocks=[]
    for cycle in range(3):
        for hot in rng.sample([None,0,1,2],4):
            for moving in rng.sample([False,True],2):
                new={None:0,0:1,1:2,2:None}[hot] if moving else hot
                rows=[]
                for pair in rng.sample(["BB","BL","LL"]*4,12):
                    scale=rng.choice([5.5,6.5,7.5,8.5])
                    sizes=[int(units[k]*scale*rng.uniform(.94,1.06)) for k in pair]
                    rows.append(dict(pair=pair,sizes=sizes,order=rng.sample(policies,3)))
                blocks.append(dict(hot=hot,new=new,moving=moving,rows=rows))
    return blocks

def timed(k,n):
    t=thread_time_ns()
    a,b,v=worker(k,n)
    return a,b,v,thread_time_ns()-t

def pair_run(pools,r,m,controller,j):
    start=clock()
    if m=="passive":
        lanes=controller.lanes()
    elif m=="fixed":
        lanes=[0,1]
    else:
        lanes=[j%3,(j+1)%3]
    futures=[pools[l].submit(timed,k,n) for l,k,n in zip(lanes,r["pair"],r["sizes"])]
    result=[f.result() for f in futures]
    rec=[[(a-start)/1e6,(b-start)/1e6,c/1e6] for a,b,_,c in result]
    if m=="passive":
        controller.observe(lanes,rec)
    delay=(clock()-start)/1e6
    for k,n,item in zip(r["pair"],r["sizes"],result):
        check(k,n,item[2])
    return dict(lanes=lanes,wait=delay,service=rec,verified=2)

def collect(batch,pools,cpus,units):
    blocks=schedule2(batch,units)
    for index,b in enumerate(blocks):
        ctrl=Passive()
        # No detector reset or phase-change label at the halfway point.
        ranges=[(0,6,b["hot"]),(6,12,b["new"])] if b["moving"] else [(0,12,b["hot"])]
        for lo,hi,h in ranges:
            with competitor(cpus[h or 0],h is not None):
                for j in range(lo,hi):
                    r=b["rows"][j]
                    r["runs"]={m:pair_run(pools,r,m,ctrl,j) for m in r["order"]}
        print(batch,index,flush=True)
    return dict(cpus=cpus,units=units,blocks=blocks)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:3]
    if len(cpus)<3:
        raise RuntimeError("requires three logical CPUs")
    with ExitStack() as stack:
        pools=[stack.enter_context(ThreadPoolExecutor(1)) for _ in cpus]
        for pool,c in zip(pools,cpus):
            pool.submit(bind,c).result()
        units=calibrate(pools)
        for batch in (2,3):
            data=collect(batch,pools,cpus,units)
            (root/f"batch{batch}.json").write_text(json.dumps(data))
