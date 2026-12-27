from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from statistics import median
from pathlib import Path
from time import perf_counter_ns as clock
import os,bz2,lzma,json,random,sys
from bench25 import competitor,bind
from wheelbase.stallfinder.pressure import sample

root=Path("trials26")
modes=("fixed","rotate","sensed")
raw=random.Random(2600).randbytes(1500000)

def worker(k,n):
    start=clock()
    value=bz2.compress(raw[:n],compresslevel=1) if k=="B" else lzma.compress(raw[:n],preset=0)
    return start,clock(),value

def check(k,n,value):
    assert 0<n<=len(raw)
    assert (bz2.decompress(value) if k=="B" else lzma.decompress(value))==raw[:n]

def calibrate(pools):
    units={}
    for k,n in (("B",46000),("L",40000)):
        costs=[]
        for _ in range(8):
            for pool in pools:
                t,e,v=pool.submit(worker,k,n).result()
                check(k,n,v)
                costs.append((e-t)/1e6)
        units[k]=n/median(costs)
    return units

def measure(pools,lanes,pair,sizes):
    start=clock()
    fs=[pools[i].submit(worker,k,n) for i,k,n in zip(lanes,pair,sizes)]
    result=[f.result() for f in fs]
    begin=clock()
    for k,n,(_,_,v) in zip(pair,sizes,result):
        check(k,n,v)
    return dict(lanes=lanes,wait=(begin-start)/1e6,
                service=[[(t-start)/1e6,(e-start)/1e6] for t,e,_ in result],verified=2)

def schedule(batch,units):
    rng=random.Random(260000+batch)
    blocks=[]
    for turn in range(6):
        for hot in rng.sample([None,0,1,2],4):
            rows=[]
            for j,pair in enumerate(rng.sample(["BB","BL","LL"]*4,12)):
                scale=rng.choice([5.5,6.5,7.5,8.5])
                sizes=[int(units[k]*scale*rng.uniform(.94,1.06)) for k in pair]
                rows.append(dict(pair=pair,sizes=sizes,order=rng.sample(modes,3)))
            blocks.append(dict(hot=hot,rows=rows))
    return blocks

def lanes(mode,j,obs):
    if mode=="fixed":
        return [0,1]
    if mode=="rotate":
        return [j%3,(j+1)%3]
    return obs["choice"]["lanes"]

def run(batch,pools,cpus,units):
    blocks=schedule(batch,units)
    for index,b in enumerate(blocks):
        hot=b["hot"]
        with competitor(cpus[hot or 0],hot is not None):
            b["obs"]=sample(cpus)
            for j,r in enumerate(b["rows"]):
                r["runs"]={m:measure(pools,lanes(m,j,b["obs"]),r["pair"],r["sizes"]) for m in r["order"]}
        print(batch,index,flush=True)
    return dict(cpus=cpus,units=units,blocks=blocks)

def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:3]
    if len(cpus)<3:
        raise RuntimeError("requires 3 logical CPUs")
    with ExitStack() as stack:
        pools=[stack.enter_context(ThreadPoolExecutor(1)) for _ in cpus]
        for pool,cpu in zip(pools,cpus):
            pool.submit(bind,cpu).result()
        units=calibrate(pools)
        print(units,flush=True)
        for batch in (0,1):
            d=run(batch,pools,cpus,units)
            (root/f"batch{batch}.json").write_text(json.dumps(d))
if __name__=="__main__":
    main()
