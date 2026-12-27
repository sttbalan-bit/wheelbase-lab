"""Controlled queues and already-running jobs. Run from a fresh directory."""
import json,random,threading,time
from pathlib import Path
from statistics import median
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from passive34 import Passive
from finish38 import request,db,channel
from score31 import audit
N=12
cases=('repeat','switch_lane','clear','running','first_time')
modes=('selective','finish')
row=dict(pair='SS',first=0,sizes=[100,100],delays=[0,0])
def schedule():
    rng=random.Random(38001)
    return [(c,rng.sample(modes,2)) for c in rng.sample(list(cases)*N,N*len(cases))]
def setup(case,j):
    if j<8:return (None if case=='first_time' else 1),row
    return {'repeat':1,'switch_lane':0,'clear':None,'running':None,'first_time':1}[case],dict(row,delays=[0,18] if case=='running' else [0,0])
def run():
    results=[]
    with ExitStack() as stack:
        sockets=[stack.enter_context(channel()) for _ in range(2)]
        pools=[stack.enter_context(ThreadPoolExecutor(1)) for _ in range(3)]
        for p in pools:p.submit(db.prepare).result()
        for case,order in schedule():
            runs={}
            for m in order:
                p=Passive(5,2,m=='shadow')
                events=[]
                for j in range(9):
                    lane,job=setup(case,j)
                    busy=None
                    if lane is not None:
                        ready=threading.Event()
                        def blocker():
                            ready.set()
                            time.sleep(.018)
                        busy=pools[lane].submit(blocker)
                        assert ready.wait(2)
                    start=time.perf_counter_ns()
                    d=p.choose() if m!='linux' else dict(action='linux',margin=1.5)
                    if m=='finish' and d['action']=='linux' and not p.pause:d['action']='finish'
                    x,vals=request(job,pools,sockets,d['action'],d['margin'])
                    if m!='linux':p.observe(x)
                    x['total']=(time.perf_counter_ns()-start)/1e6
                    x['decision']=d
                    assert len(vals)==2 and all(v==db.reference(100) for _,v in vals)
                    events.append(x)
                    if busy:busy.result()
                runs[m]=events
            results.append(dict(case=case,runs=runs))
    return results
def replay(results):
    assert len(results)==len(schedule())
    for trial,(case,order) in zip(results,schedule()):
        assert trial['case']==case and list(trial['runs'])==order
        for m,events in trial['runs'].items():
            assert len(events)==9
            p=Passive(5,2,m=='shadow')
            for j,x in enumerate(events):
                expected=p.choose() if m!='linux' else dict(action='linux',margin=1.5)
                if m=='finish' and expected['action']=='linux' and not p.pause:expected['action']='finish'
                assert expected==x['decision'] and x['wait']<=x['total']<float('inf')
                audit(x,setup(case,j)[1],expected['action'],expected['margin'])
                if m!='linux':p.observe(x)
    out={}
    for c in cases:
        out[c]={}
        for m in modes:
            runs=[t['runs'][m] for t in results if t['case']==c]
            out[c][m]=dict(median_ms=median(r[-1]['total'] for r in runs),
                moves=sum(r[-1]['outcome']=='moved' for r in runs),
                training_moves=sum(x['outcome']=='moved' for r in runs for x in r[:-1]),
                median_all_ms=median(sum(x['total'] for x in r) for r in runs))
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    raw=Path('queue38.json')
    if not raw.exists():raw.write_text(json.dumps(run()))
    print(json.dumps(replay(json.loads(raw.read_text())),indent=2))
