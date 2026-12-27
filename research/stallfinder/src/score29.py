"""Reconstruct all routing choices. Bootstrap paired whole-block differences."""
from bench29 import Hybrid,History, schedule,root,json,random,policies,Extended,Adaptive
from statistics import mean
from collections import Counter
import sys,math

def load(batch,modes,classes):
    data=json.loads((root/f"batch{batch}.json").read_text())
    assert len(set(data["cpus"]))==3 and len(data["blocks"])==12
    out=[]
    for b,e in zip(data["blocks"],schedule(batch,data["units"],modes)):
        assert all(b[k]==v for k,v in e.items()) and list(b["runs"])==e["order"]
        pace=b["pace"]
        block={"batch":batch,"pace":pace}
        for m,r in b["runs"].items():
            ctrl=None if m=="linux" else classes[m]()
            ev=r["events"]
            assert len(ev)==24 and r["verified"]==48 and r["last"]>r["first"]>=0
            assert math.isfinite(r["elapsed"]) and r["elapsed"]>=sum(x["wait"] for x in ev)
            exposure=[]
            for j,x in enumerate(ev):
                assert x["lanes"]==(ctrl.lanes() if ctrl else [0,1])
                assert math.isfinite(x["wait"]) and len(x["records"])==2
                for (a,c,end,v,u),d in zip(x["records"],b["rows"][j]["delays"]):
                    assert 0<=a<=c<=end<=x["wait"] and 0<=u<=v and math.isfinite(v)
                    assert c-a>=d-.1
                spans=[(c,end,u) for a,c,end,v,u in x["records"]]
                expected_sample=m=="adaptive" or (isinstance(ctrl,Hybrid) and ctrl.needs_sample())
                assert (x["counters"] is not None)==expected_sample
                if m in ("linux","phase27"):
                    assert x["state"] is None
                if ctrl:
                    exposure.append(b["seq"][j//pace] in x["lanes"])
                    if m=="phase27":
                        ctrl.observe(x["lanes"],spans)
                    elif m=="entry":
                        assert ctrl.update_pair(x["lanes"],spans,[v[0] for v in x["records"]],x["counters"])==x["state"]
                    else:
                        assert ctrl.update(x["lanes"],spans,x["counters"])==x["state"]
            waits=[x["wait"] for x in ev]
            lags=[]
            if ctrl:
                for j in range(pace,24,pace):
                    lags.append(next((i for i,v in enumerate(exposure[j:j+pace]) if not v),pace))
            block[m]=dict(waits=waits,stalls=sum(t>=10 for t in waits),
                          elapsed=r["elapsed"],bg=1000*(r["last"]-r["first"])/r["elapsed"],
                          samples=sum(x["counters"] is not None for x in ev),units=r["last"]-r["first"],exposed=sum(exposure),lags=lags,
                          unresolved=lags.count(pace),states=[x["state"] for x in ev if x["state"]])
        out.append(block)
    return out

def compare(blocks,base,test):
    groups={}
    for b in blocks:
        x,y=b[base],b[test]
        groups.setdefault((b["batch"],b["pace"]),[]).append((x["stalls"]-y["stalls"],x["elapsed"]-y["elapsed"],x["bg"],y["bg"]))
    def metric(sample):
        a,b,c,d=map(sum,zip(*sample))
        return a,b,100*d/c
    v=metric(sum(groups.values(),[]))
    rng=random.Random(28001)
    draws=[metric([x for group in groups.values() for x in rng.choices(group,k=len(group))]) for _ in range(4000)]
    return {k:[n,sorted(col)[100],sorted(col)[3899]] for k,n,col in zip(("saved","ms_saved","retained"),v,zip(*draws))}

def summary(blocks,modes,test,ci=False):
    out={}
    for m in modes:
        w=[x for b in blocks for x in b[m]["waits"]]
        lag=[x for b in blocks for x in b[m]["lags"]]
        out[m]=dict(n=len(w),stalls=sum(x>=10 for x in w),mean=mean(w),p95=sorted(w)[math.ceil(.95*len(w))-1],
                    bg=mean(b[m]["bg"] for b in blocks),losses=sum(b[m]["bg"]<.95*b["linux"]["bg"] for b in blocks),
                    worst=min(100*b[m]["bg"]/b["linux"]["bg"] for b in blocks),
                    exposed=sum(b[m]["exposed"] for b in blocks) if lag else None,
                    changes=len(lag),lag=mean(lag) if lag else None,
                    unresolved=sum(b[m]["unresolved"] for b in blocks) if lag else None,
                    events=dict(Counter(v for b in blocks for v in b[m]["states"])),
                    samples=sum(b[m]["samples"] for b in blocks),units=sum(b[m]["units"] for b in blocks))
        if ci and m!=test:
            out["vs_"+m]=compare(blocks,m,test)
    return out

def evaluate(start=0,modes=policies,classes=None,test="hybrid"):
    if classes is None:
        classes={"adaptive":Adaptive,"phase27":Extended,"history":History,"hybrid":Hybrid}
    a,b=[load(i,modes,classes) for i in (start,start+1)]
    groups={"all":a+b,"first":a,"repeat":b}
    groups.update({str(i):[r for r in a+b if r["pace"]==i] for i in (4,8,12)})
    return {k:summary(g,modes,test,k=="all") for k,g in groups.items()}

def save(out,name):
    path=root/name
    if "--verify" in sys.argv:
        assert out==json.loads(path.read_text())
        print("Verified",name)
    else:
        path.write_text(json.dumps(out,indent=2))
        print(out["all"])
        for k,v in out.items():
            print(k,[(m,x["stalls"],round(x["bg"]),x["losses"]) for m,x in v.items() if "n" in x])

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    save(evaluate(),"summary.json")
