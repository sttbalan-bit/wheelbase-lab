from passive26 import (pair_run,schedule2,Passive,competitor,calibrate,bind,random,
                       root,json,os,ExitStack,ThreadPoolExecutor)

def allow(cpus):
    os.sched_setaffinity(0,set(cpus))
    assert os.sched_getaffinity(0)==set(cpus)

def design(batch,units):
    rng=random.Random(263000+batch)
    blocks=schedule2(batch,units)
    for b in blocks:
        b["order"]=rng.sample(["linux","passive"],2)
        for r in b["rows"]:
            del r["order"]
    return blocks

def collect(batch,pools,cpus,units):
    blocks=design(batch,units)
    for i,b in enumerate(blocks):
        for mode in b["order"]:
            ctrl=Passive()
            spans=[(0,6,b["hot"]),(6,12,b["new"])] if b["moving"] else [(0,12,b["hot"])]
            for lo,hi,h in spans:
                with competitor(cpus[h or 0],h is not None):
                    for j in range(lo,hi):
                        r=b["rows"][j]
                        r.setdefault("runs",{})[mode]=pair_run(pools[mode],r,"fixed" if mode=="linux" else mode,ctrl,j)
        print(batch,i,flush=True)
    return dict(cpus=cpus,units=units,blocks=blocks)

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cpus=sorted(os.sched_getaffinity(0))[:3]
    if len(cpus)!=3:
        raise RuntimeError("requires three logical CPUs")
    with ExitStack() as stack:
        pools={k:[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(n)] for k,n in (("passive",3),("linux",2))}
        for pool,cpu in zip(pools["passive"],cpus):
            pool.submit(bind,cpu).result()
        for pool in pools["linux"]:
            pool.submit(allow,cpus).result()
        units=calibrate(pools["passive"])
        calibrate(pools["linux"])
        for batch in (4,5):
            data=collect(batch,pools,cpus,units)
            (root/f"batch{batch}.json").write_text(json.dumps(data))
