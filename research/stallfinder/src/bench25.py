"""Reproducible paired pressure experiment on private worker threads."""
from bench24 import ThreadPoolExecutor,json,random,os,bind,worker,measure,check,median
from wheelbase.stallfinder.distribution import fit,estimate
from contextlib import contextmanager
from pathlib import Path
import time,subprocess,sys

root=Path("trials25")
LOAD="""import time,sys,zlib,os
os.sched_setaffinity(0,{int(sys.argv[1])})
assert os.sched_getaffinity(0)=={int(sys.argv[1])}
end=time.monotonic()+30
buf=b'x'*65536
print('ready',flush=True)
while time.monotonic()<end:
    zlib.compress(buf)
"""

@contextmanager
def competitor(cpu,enabled):
    if not enabled:
        yield
        return
    proc=subprocess.Popen([sys.executable,"-c",LOAD,str(cpu)],stdout=subprocess.PIPE,text=True)
    try:
        if proc.stdout.readline().strip()!="ready":
            raise RuntimeError("competitor startup")
        time.sleep(.01)
        yield
        if proc.poll() is not None:
            raise RuntimeError("competitor ended early")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=5)
        proc.stdout.close()

def schedule(batch,turn,units):
    rng=random.Random(251000+batch*100+turn)
    templates=[]
    # Keep byte counts identical across the eight calibration rounds.
    size_rng=random.Random(259000+(batch*100+turn if batch else 0))
    for placement in ("shared","separate"):
        for pair in ("PP","PS","PZ","SS","SZ","ZZ"):
            for band,scale in (("near",4.2),("large",6.1)):
                sizes=[int(units[k]*scale*size_rng.uniform(.94,1.06)) for k in pair]
                templates.append(dict(placement=placement,pair=pair,band=band,sizes=sizes))
    result=[]
    for pressure in rng.sample(["quiet","load"],2):
        for row in rng.sample(templates,len(templates)):
            modes=["serial","parallel"]+(["adaptive"] if batch else [])
            result.append(dict(**row,pressure=pressure,order=rng.sample(modes,len(modes)),turn=turn))
    return result

def main(revised=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:2]
    if len(cpus)<2:
        raise RuntimeError("need two logical CPUs")
    with ThreadPoolExecutor(1) as a,ThreadPoolExecutor(1) as b:
        for pool,c in zip((a,b),cpus):
            pool.submit(bind,c).result()
        units={}
        for k,n in {"Z":185000,"P":155000,"S":22000}.items():
            times=[]
            for _ in range(10):
                for pool in (a,b):
                    v,t,e,_=pool.submit(worker,k,n).result()
                    check(k,n,v)
                    times.append((e-t)/1e6)
            units[k]=n/median(times)
        if revised:
            from refine25 import refined as infer
            data=json.loads((root/"batch0.json").read_text())
            assert data["cpus"]==cpus
            units=data["units"]
            model=json.loads((root/"model2.json").read_text())
        else:
            infer=estimate
        for batch in ((3,4) if revised else (0,1,2)):
            rows=[]
            for turn in range(4 if batch else 8):
                items=schedule(batch,turn,units)
                for block in (items[:24],items[24:]):
                    with competitor(cpus[0],block[0]["pressure"]=="load"):
                        for r in block:
                            b.submit(bind,cpus[int(r["placement"]=="separate")]).result()
                            if batch:
                                r["prediction"]=infer(model,r["placement"],r["pair"],r["band"],r["pressure"])
                            r["runs"]={m:measure((a,b),r,r["prediction"]["action"] if m=="adaptive" else m) for m in r["order"]}
                            rows.append(r)
                print(batch,turn,flush=True)
            if not batch:
                model=fit(rows)
                (root/"model.json").write_text(json.dumps(model,indent=2))
            (root/f"batch{batch}.json").write_text(json.dumps(dict(cpus=cpus,units=units,rows=rows)))
if __name__=="__main__":
    main("--revised" in sys.argv)
