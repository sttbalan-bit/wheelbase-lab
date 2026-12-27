from passive34 import Passive
import random,math,json
from statistics import mean
from bench35 import root,schedule,limits,Cooldown,modes
from score31 import audit as check_event

def audit():
    if not __debug__:raise RuntimeError("Assertions required")
    d=json.loads((root/'raw.json').read_text())
    n=len(d['cpus'])
    assert n in (2,3) and len(set(d['cpus']))==n
    assert list(d['batches'])==['3501','3502']
    assert limits(d['calibration'])==d['limits']
    rows=[]
    learners={(m,k):Passive(t,n,True) for k,t in d['limits'].items() for m in ('shadow','learn')}
    for batch in (3500,3501,3502):
        cal=batch==3500
        blocks=d['calibration'] if cal else d['batches'][str(batch)]
        expected=schedule(batch,d['units'],n)
        if cal:expected=[b for b in expected if b['pace']==8]
        assert len(blocks)==len(expected)
        for b,ref in zip(blocks,expected):
            assert all(b[k]==v for k,v in ref.items())
            assert list(b['runs'])==(['fixed'] if cal else ref['order'])
            limit=d['limits'][b['domain']]
            row={'batch':batch,'domain':b['domain']}
            for m,r in b['runs'].items():
                assert r['verified']==48 and len(r['events'])==24 and r['last']>r['first']>=0
                assert 0<r['cpu']<math.inf
                ctrl=Cooldown()
                learner=learners.get((m,b['domain']))
                for x,job in zip(r['events'],ref['rows']):
                    action,margin=('linux' if m in ('A','B','learn') else m),1.5
                    if learner:
                        pred=learner.choose()
                        assert x['decision']==pred
                        if m=='shadow':action,margin=pred['action'],pred['margin']
                    assert x['wait']<=x['total']<math.inf
                    assert 0<=x['grace']<=x['total']
                    if action!='watch':assert x['grace']==0
                    assert x['outcome'] in ('none','observed') and x['worker']==[0,1]
                    check_event(x,job,'watch' if action=='signal' else action,margin)
                    if learner:learner.observe(x)
                w=[x['total'] for x in r['events']]
                assert sum(w)<=r['elapsed']<math.inf
                row[m]=dict(w=w,extra=sum(max(0,t-limit) for t in w),cpu=r['cpu'],
                    bg=1000*(r['last']-r['first'])/r['elapsed'],sleeps=sum(x['grace']>0 for x in r['events']),armed=sum(x.get('decision',{}).get('action','linux')!='linux' for x in r['events']),moves=sum(x['outcome']=='moved' for x in r['events']))
            if not cal:rows.append(row)
    summary={}
    for m in modes:
        waits=[t for row in rows for t in row[m]['w']]
        assert len(waits)==576
        summary[m]=dict(mean=mean(waits),p95=sorted(waits)[547],stalls10=sum(t>=10 for t in waits),
            **{k:sum(r[m][k] for r in rows) for k in ('extra','cpu','moves','armed','sleeps')},bg=mean(r[m]['bg'] for r in rows))
    def metric(row,m,k):
        return (row['A'][k]+row['B'][k])/2 if m=='pooled' else row[m][k]
    def compare(base,test):
        groups=[[metric(r,base,'extra')-r[test]['extra'] for r in rows if r['domain']==domain and r['batch']==batch]
                for batch in (3501,3502) for domain in ('sales','compression')]
        assert all(len(g)==6 for g in groups)
        rng=random.Random(35009)
        draws=sorted(sum(sum(rng.choices(g,k=6)) for g in groups) for _ in range(5000))
        return dict(saved_ms=sum(map(sum,groups)),interval=[draws[125],draws[4874]],
                    batches=[sum(groups[i])+sum(groups[i+1]) for i in (0,2)])
    contrasts={test+'_vs_'+base:compare(base,test) for base,test in (
        ('pooled','shadow'),('A','B'),('pooled','learn'),('pooled','signal'),('signal','watch'),('learn','shadow'))}
    a=summary['shadow']
    b={k:metric(summary,'pooled',k) for k in ('extra','mean','cpu','bg')}
    c=contrasts['shadow_vs_pooled']
    checks=dict(reduction=b['extra']>0 and a['extra']<=.9*b['extra'],
        both_batches=min(c['batches'])>0,noise=c['saved_ms']>abs(contrasts['B_vs_A']['saved_ms']),
        interval=c['interval'][0]>0,mean=a['mean']<=b['mean'],cpu=a['cpu']<=1.05*b['cpu'],
        background=a['bg']>=.95*b['bg'])
    return dict(status='RUN_GATES_MET' if all(checks.values()) else 'HOLD',checks=checks,
        cpus=n,verified=6912,calibration_verified=192,limits=d['limits'],metrics=summary,comparisons=contrasts)
if __name__=='__main__':
    assert audit()==json.loads((root/'summary.json').read_text())
    print('Replay passed')
