"""Irregular queue validation. Fresh matched continuous histories."""
from finish38 import request,db,channel
from passive34 import Passive
from score31 import audit
from statistics import median,mean
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random,time,threading,json,os
modes=['linux','recheck','longer']
def schedule():
    rng=random.Random(seed)
    for block in range(12):
        rows=[]
        for case in rng.sample(['clear']*10+['running']*4+[4,8,18]*4,26):
            rows.append([case,rng.randrange(2),rng.randrange(2),rng.choice([100,400,1000])])
        yield rng.sample(modes,3),rows
def choose(p,m):
    if m=='linux':return dict(action='linux',margin=1.5)
    d=p.choose()
    if d['action']=='linux':d['action']='finish'
    if m=='longer':d['margin']=max(2.5,d['margin'])
    return d
def run():
    n=min(3,len(os.sched_getaffinity(0)))
    state={m:Passive(5,n) for m in modes}
    blocks=[]
    with ExitStack() as stack:
        sockets=[stack.enter_context(channel()) for _ in range(2)]
        pools=[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(3)]
        for p in pools:p.submit(db.prepare).result()
        for order,rows in schedule():
            runs={}
            for m in order:
                history=[]
                p=state[m]
                for case,lane,first,size in rows:
                    delays=[0,0]
                    if case=='running':delays[lane]=8
                    job=dict(pair='SS',sizes=[size]*2,first=first,delays=delays)
                    busy=None
                    if type(case)==int:
                        ready=threading.Event()
                        def block():
                            ready.set()
                            time.sleep(case/1000)
                        busy=pools[lane].submit(block)
                        assert ready.wait(2)
                    start=time.perf_counter_ns()
                    d=choose(p,m)
                    x,vals=request(job,pools,sockets,d['action'],d['margin'])
                    if m!='linux':p.observe(x)
                    x['total']=(time.perf_counter_ns()-start)/1e6
                    x['decision']=d
                    assert len(vals)==2 and all(v==db.reference(size) for _,v in vals)
                    if busy:busy.result()
                    history.append(x)
                runs[m]=history
            blocks.append(runs)
    return dict(n=n,blocks=blocks)
def replay(data):
    assert len(data['blocks'])==12
    state={m:Passive(5,data['n']) for m in modes}
    results={m:[] for m in modes}
    for (order,rows),b in zip(schedule(),data['blocks']):
        assert list(b)==order
        for m,xs in b.items():
            assert len(xs)==len(rows)
            p=state[m]
            for x,(case,lane,first,size) in zip(xs,rows):
                d=choose(p,m)
                assert d==x['decision'] and x['wait']<=x['total']<float('inf')
                audit(x,dict(first=first),d['action'],d['margin'])
                results[m].append((case,x['total'],x['outcome']=='moved',x['idx']==lane,p.pause>0))
                if m!='linux':p.observe(x)
    out={}
    for m,v in results.items():
        out[m]=dict(mean_ms=mean(x[1] for x in v),p95_ms=sorted(x[1] for x in v)[296],
          queued=sum(type(c)==int and moved and same for c,t,moved,same,pause in v),
          paused_queues=sum(type(c)==int and pause for c,t,moved,same,pause in v),
          other_moves=sum(moved and (type(c)!=int or not same) for c,t,moved,same,pause in v),
          clear_median=median(x[1] for x in v if x[0]=='clear'))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    results={}
    for seed in (40001,40002,40003):
        f=Path(f'stream40_{seed}.json')
        if not f.exists():f.write_text(json.dumps(run()))
        out=replay(json.loads(f.read_text()))
        a=out['longer']
        ok=(a['queued']>=130 and a['other_moves']==0 and a['mean_ms']<=.65*out['linux']['mean_ms'] and a['mean_ms']<=1.25*out['recheck']['mean_ms'] and a['clear_median']<=out['linux']['clear_median']+.25)
        results[seed]=dict(metrics=out,passed=ok)
    print(json.dumps(results,indent=2))
