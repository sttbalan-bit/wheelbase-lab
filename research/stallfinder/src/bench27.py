"""Mixed socket/compression workloads with a measured background service."""
import multiprocessing as mp
import time,threading,socket,zlib
from contextlib import contextmanager
from linux26 import (root as previous,allow,ExitStack,ThreadPoolExecutor,bind,calibrate,
                     os,random,json,Passive)
from bench26 import check,worker,clock
from wheelbase.stallfinder.mixed import ComputeOnly
root=previous.parent/"trials27"
modes=("linux","passive","compute")

def background(cpu,ready,stop,counter):
    bind(cpu)
    data=b"q"*65536
    ref=zlib.compress(data)
    deadline=time.monotonic()+20
    ready.set()
    while not stop.is_set() and time.monotonic()<deadline:
        if zlib.compress(data)!=ref:
            raise RuntimeError("invalid background output")
        with counter.get_lock():
            counter.value+=1

@contextmanager
def load(cpu):
    if cpu is None:
        yield None
        return
    ctx=mp.get_context("spawn")
    ready,stop=ctx.Event(),ctx.Event()
    count=ctx.Value("Q",0)
    proc=ctx.Process(target=background,args=(cpu,ready,stop,count))
    proc.start()
    try:
        if not ready.wait(8):
            raise RuntimeError("background startup failed")
        time.sleep(.012)
        yield count
        if not proc.is_alive():
            raise RuntimeError("competitor stopped early")
    finally:
        stop.set()
        proc.join(2)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        if proc.exitcode!=0:
            raise RuntimeError("competitor failure")

@contextmanager
def channel():
    client,peer=socket.socketpair()
    client.settimeout(3)
    def serve():
        with peer:
            while True:
                request=peer.recv(1)
                if not request:
                    return
                time.sleep(request[0]/1000)
                peer.sendall(request)
    t=threading.Thread(target=serve,daemon=True)
    t.start()
    try:
        yield client
    finally:
        client.close()
        t.join(4)
        if t.is_alive():
            raise RuntimeError("socket cleanup failed")

def work(k,n,delay,client):
    a=clock()
    cpu=time.thread_time_ns()
    if delay:
        token=bytes([delay])
        client.sendall(token)
        assert client.recv(1)==token
    c=time.thread_time_ns()
    start,end,value=worker(k,n)
    done=time.thread_time_ns()
    return (a,start,end,done-cpu,done-c),value

def schedule(batch,units,variants=modes):
    rng=random.Random(270010+batch)
    out=[]
    for cycle in range(3):
        for hot in (None,0,1,2):
            for mixed in (False,True):
                rows=[]
                for j in range(16):
                    pair=rng.choice(("BL","LB","BB","LL"))
                    delays=[0,0]
                    if mixed:
                        delays[rng.randrange(2)]=rng.choice((3,4,5))
                    sizes=[int(units[k]*rng.uniform(5.3,7.6)*(0.69 if d else 1)) for k,d in zip(pair,delays)]
                    rows.append(dict(pair=pair,sizes=sizes,delays=delays))
                out.append(dict(hot=hot,mixed=mixed,rows=rows,order=rng.sample(variants,len(variants))))
    rng.shuffle(out)
    return out

def runblock(block,mode,pools,cpus,socks,controllers):
    h=block["hot"]
    ctrl=controllers[mode]() if mode!="linux" else None
    chosen=pools["linux" if ctrl is None else "pinned"]
    events=[]
    outputs=[]
    with load(None if h is None else cpus[h]) as count:
        first=count.value if count else 0
        origin=clock()
        for r in block["rows"]:
            start=clock()
            lanes=ctrl.lanes() if ctrl else [0,1]
            fs=[chosen[l].submit(work,k,n,d,s) for l,k,n,d,s in zip(lanes,r["pair"],r["sizes"],r["delays"],socks)]
            values=[f.result() for f in fs]
            rec=[[(a-start)/1e6,(b-start)/1e6,(e-start)/1e6,c/1e6,u/1e6] for (a,b,e,c,u),_ in values]
            if ctrl:
                ctrl.observe(lanes,[(a,e,c) if mode=="passive" else (b,e,u) for a,b,e,c,u in rec])
            events.append(dict(lanes=lanes,records=rec,wait=(clock()-start)/1e6))
            outputs.append(values)
        elapsed=(clock()-origin)/1e6
        last=count.value if count else 0
    for r,values in zip(block["rows"],outputs):
        for k,n,(_,v) in zip(r["pair"],r["sizes"],values):
            check(k,n,v)
    return dict(events=events,elapsed=elapsed,first=first,last=last,verified=len(outputs)*2)

def main(batches=(0,1),variants=modes,controllers=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    if controllers is None:
        controllers={"passive":Passive,"compute":ComputeOnly}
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
        for batch in batches:
            blocks=schedule(batch,units,variants)
            for i,b in enumerate(blocks):
                b["runs"]={m:runblock(b,m,pools,cpus,socks,controllers) for m in b["order"]}
                print(batch,i,flush=True)
            (root/f"batch{batch}.json").write_text(json.dumps(dict(cpus=cpus,units=units,blocks=blocks)))
if __name__=="__main__":
    main()
