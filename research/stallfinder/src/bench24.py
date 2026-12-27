"""Matched dependency benchmark. Only the private worker threads change affinity."""
import itertools, json, os, random, sqlite3, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from wheelbase.stallfinder.interference import train,predict

clock=time.perf_counter_ns
local=threading.local()
raw=random.Random(240).randbytes(1500000)
root=Path("trials24")

def calc(k,n):
    if k=="Z":
        return zlib.compress(raw[:n])
    if k=="P":
        total=0
        for i in range(1,n+1):
            total+=i
        return total
    if not hasattr(local,"db"):
        local.db=sqlite3.connect(":memory:")
    return local.db.execute("WITH RECURSIVE c(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM c WHERE n<?) SELECT sum(n) FROM c",(n,)).fetchone()[0]

def check(k,n,value):
    if k=="Z":
        assert 0<n<=len(raw) and zlib.decompress(value)==raw[:n]
    else:
        assert value==n*(n+1)//2

def worker(k,n):
    start=clock()
    t=time.thread_time_ns()
    value=calc(k,n)
    return value,start,clock(),time.thread_time_ns()-t

def join(a,b):
    t=clock()
    return t,tuple(len(x) if isinstance(x,bytes) else x for x in (a,b))

def bind(cpu):
    os.sched_setaffinity(0,{cpu})
    assert os.sched_getaffinity(0)=={cpu}

def measure(pools,r,action):
    a,b=pools
    pair=r["pair"]
    n,m=r["sizes"]
    cpu=time.process_time_ns()
    start=clock()
    f=a.submit(worker,pair[0],n)
    if action=="serial":
        f.result()
    g=b.submit(worker,pair[1],m)
    x,y=f.result(),g.result()
    begin,result=join(x[0],y[0])
    used=(time.process_time_ns()-cpu)/1e6
    for k,size,v in zip(pair,(n,m),(x,y)):
        check(k,size,v[0])
    assert result==tuple(len(z[0]) if k=="Z" else size*(size+1)//2 for z,k,size in zip((x,y),pair,(n,m)))
    return dict(wait=(begin-start)/1e6,cpu=used,action=action,
                jobs=[[(v[1]-start)/1e6,(v[2]-start)/1e6,v[3]/1e6] for v in (x,y)],verified=3)

def schedule(seed,count,units):
    rng=random.Random(seed)
    rows=[]
    for placement,ks,band in itertools.product(("shared","separate"),itertools.combinations_with_replacement("PSZ",2),("near","large")):
        for _ in range(count):
            pair="".join(rng.sample(ks,2))
            target=4.35 if band=="near" else 6.3
            sizes=[max(1,int(units[k]*target*rng.uniform(.88,1.12))) for k in pair]
            rows.append(dict(placement=placement,pair=pair,band=band,sizes=sizes))
    rng.shuffle(rows)
    return rows

def main():
    cpus=sorted(os.sched_getaffinity(0))[:2]
    if len(cpus)<2:
        raise RuntimeError("requires two logical CPUs")
    with ThreadPoolExecutor(1) as a,ThreadPoolExecutor(1) as b:
        for pool,c in zip((a,b),cpus):
            pool.submit(bind,c).result()
        units={}
        for k,n in {"Z":185000,"P":155000,"S":22000}.items():
            samples=[]
            for _ in range(10):
                for pool in (a,b):
                    v,t,e,_=pool.submit(worker,k,n).result()
                    check(k,n,v)
                    samples.append((e-t)/1e6)
            units[k]=n/median(samples)
        print(units,flush=True)
        for batch,count in enumerate((12,10,10)):
            seed=840000+batch
            rng=random.Random(seed+999)
            rows=schedule(seed,count,units)
            for r in rows:
                b.submit(bind,cpus[int(r["placement"]=="separate")]).result()
                modes=["serial","parallel"]
                if batch:
                    r["prediction"]=predict(model,r["placement"],r["pair"],r["band"])
                    modes.append("adaptive")
                rng.shuffle(modes)
                r["runs"]={m:measure((a,b),r,r["prediction"]["action"] if m=="adaptive" else m) for m in modes}
            if not batch:
                model=train(rows)
                (root/"model.json").write_text(json.dumps(model,indent=2))
            (root/f"batch{batch}.json").write_text(json.dumps(dict(seed=seed,cpus=cpus,units=units,rows=rows)))
            print(batch,len(rows),flush=True)
if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
