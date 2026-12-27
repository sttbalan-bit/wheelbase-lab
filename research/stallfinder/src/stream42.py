"""Irregular queue validation. Fresh matched continuous histories."""
from finish38 import request,db,channel
from passive34 import Passive
from score31 import audit
from statistics import median,mean
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random,time,threading,json,os,itertools
modes=['linux','recheck','shared']
def schedule():
    rng=random.Random(seed)
    for order in rng.sample(list(itertools.permutations(modes))*2,12):
        rows=[]
        for case in rng.sample(['clear']*10+['running']*4+[4,8,18]*4,26):
            rows.append(['clear' if clean else case,rng.randrange(2),rng.randrange(2),rng.choice([100,400,1000])])
        yield list(order),rows
def choose(p,m):
    if m in ('linux','shared'):return dict(action='linux',margin=1.5)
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
        shared=stack.enter_context(ThreadPoolExecutor(3,initializer=db.prepare))
        barrier=threading.Barrier(3,timeout=10)
        for f in [shared.submit(barrier.wait) for _ in range(3)]:f.result()
        for order,rows in schedule():
            runs={}
            for m in order:
                lanes=[shared]*3 if m=="shared" else pools
                history=[]
                blockers=[]
                wall=time.perf_counter_ns()
                cpu=time.process_time_ns()
                p=state[m]
                for case,lane,first,size in rows:
                    delays=[0,0]
                    if case=='running':delays[lane]=8
                    job=dict(pair='SS',sizes=[size]*2,first=first,delays=delays)
                    busy=None
                    if type(case)==int:
                        blockers.append(lanes[lane].submit(time.sleep,case/1000))
                    start=time.perf_counter_ns()
                    d=choose(p,m)
                    x,vals=request(job,lanes,sockets,d['action'],d['margin'])
                    if m=='recheck':p.observe(x)
                    x['total']=(time.perf_counter_ns()-start)/1e6
                    x['decision']=d
                    assert len(vals)==2 and all(v==db.reference(size) for _,v in vals)

                    history.append(x)
                for blocker in blockers:blocker.result()
                runs[m]=dict(events=history,cpu=(time.process_time_ns()-cpu)/1e6,wall=(time.perf_counter_ns()-wall)/1e6)
            blocks.append(runs)
    return dict(n=n,blocks=blocks)
def replay(data):
    assert len(data['blocks'])==12
    state={m:Passive(5,data['n']) for m in modes}
    results={m:[] for m in modes}
    for (order,rows),b in zip(schedule(),data['blocks']):
        assert list(b)==order
        for m,rec in b.items():
            xs=rec['events']
            assert 0<rec['cpu']<float('inf') and sum(x['total'] for x in xs)<=rec['wall']<float('inf')
            assert len(xs)==len(rows)
            p=state[m]
            for x,(case,lane,first,size) in zip(xs,rows):
                d=choose(p,m)
                assert d==x['decision'] and x['wait']<=x['total']<float('inf')
                audit(x,dict(first=first),d['action'],d['margin'])
                results[m].append((case,x['total'],x['outcome']=='moved',x['idx']==lane,p.pause>0))
                if m=='recheck':p.observe(x)
    out={}
    for m,v in results.items():
        out[m]=dict(wall=sum(b[m]['wall'] for b in data['blocks']),cpu=sum(b[m]['cpu'] for b in data['blocks']),mean_ms=mean(x[1] for x in v),p95_ms=sorted(x[1] for x in v)[296],
          queued=sum(type(c)==int and moved and same for c,t,moved,same,pause in v),
          paused_queues=sum(type(c)==int and pause for c,t,moved,same,pause in v),
          other_moves=sum(moved and (type(c)!=int or not same) for c,t,moved,same,pause in v),
          clear_median=median(x[1] for x in v if x[0]=='clear'))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    results={}
    for seed in (42001,42002,42003):
        tests={}
        for clean in (False,True):
            key='clean' if clean else 'loaded'
            f=Path(f'stream42_{seed}_{key}.json')
            if not f.exists():f.write_text(json.dumps(run()))
            tests[key]=replay(json.loads(f.read_text()))
        a,b=tests['loaded'],tests['clean']
        tests['passed']=all(a['recheck']['wall']<=.90*a[m]['wall'] and a['recheck']['cpu']<=1.25*a[m]['cpu'] and b['recheck']['wall']<=1.05*b[m]['wall'] for m in ('linux','shared'))
        results[seed]=tests
    print(json.dumps(results,indent=2))
