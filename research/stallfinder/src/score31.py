"""Audit all matched handoffs and compare whole blocks."""
from bench31 import Cooldown,schedule,root,json,modes,pending_at
from score29 import compare
from statistics import mean,median
from collections import Counter
import sys,math

def audit(x,r,mode,margin):
    sent,entered=x["sent"],x["entered"]
    assert len(sent)==len(entered)==2 and x["started"]==[1,1]
    assert sent[r["first"]]<=sent[1-r["first"]]
    assert math.isfinite(x["wait"]) and all(0<=s<=e<=x["wait"] for s,e in zip(sent,entered))
    idx=x["idx"]
    if mode in ("fixed","linux"):
        assert idx is None and x["alert"] is None and x["snapshot"] is None
    else:
        assert x["alert"]<=x["wait"] and all(t in (None,e) for t,e in zip(x["snapshot"],entered))
        assert idx==pending_at(sent,x["snapshot"],x["alert"],margin)
    workers=[0,1]
    if idx is None:
        assert x["outcome"]=="none" and x["submitted"] is None
    elif mode=="watch":
        assert x["outcome"]=="observed" and x["submitted"] is None
    else:
        assert x["alert"]<=x["submitted"]<=x["wait"]
        assert x["outcome"] in ("moved","running","fallback")
        if x["outcome"]=="moved":
            assert x["alert"]<=entered[idx]
            workers[idx]=2
    assert x["worker"]==workers and x["canceled"]==(x["outcome"] in ("moved","fallback"))

def load(batch,variants=modes,margins=None):
    d=json.loads((root/f"batch{batch}.json").read_text())
    assert len(set(d["cpus"]))==3 and len(d["blocks"])==12
    out=[]
    for b,expected in zip(d["blocks"],schedule(batch,d["units"],variants)):
        assert list(b["runs"])==b["order"] and all(b[k]==v for k,v in expected.items())
        z=dict(batch=(batch,b["domain"]),pace=b["pace"],domain=b["domain"])
        for m,r in b["runs"].items():
            assert len(r["events"])==24 and r["verified"]==48 and r["last"]>r["first"]>=0
            assert math.isfinite(r["cpu"]) and r["cpu"]>0
            events=r["events"]
            ctrl=Cooldown()
            hits=0
            for j,(x,row) in enumerate(zip(events,b["rows"])):
                audit(x,row,m,(margins or {}).get(m,1.5))
                if m=="cool":
                    assert x["order"]==ctrl.order and sorted(ctrl.order)==[0,1,2]
                if x["idx"] is not None:
                    hits+=ctrl.order[x["idx"]]==b["seq"][j//b["pace"]]
                if m=="cool":
                    ctrl.finish(x["idx"],x["outcome"])
            waits=[x["wait"] for x in events]
            assert math.isfinite(r["elapsed"]) and r["elapsed"]>=sum(waits)
            z[m]=dict(waits=waits,events=events,hits=hits,cpu=r["cpu"],elapsed=r["elapsed"],
                      stalls=sum(w>=10 for w in waits),bg=1000*(r["last"]-r["first"])/r["elapsed"])
        out.append(z)
    return out

def summarize(rows,variants,target):
    out={}
    for m in variants:
        events=[e for r in rows for e in r[m]["events"]]
        w=[e["wait"] for e in events]
        moved=[e for e in events if e["outcome"]=="moved"]
        def middle(a):
            return median(a) if a else None
        out[m]=dict(n=len(w),stalls=sum(t>=10 for t in w),mean=mean(w),
                    p95=sorted(w)[math.ceil(.95*len(w))-1],cpu=mean(r[m]["cpu"] for r in rows),
                    bg=mean(r[m]["bg"] for r in rows),bg_losses=sum(r[m]["bg"]<.95*r["fixed"]["bg"] for r in rows),
                    hits=sum(r[m]["hits"] for r in rows),outcomes=dict(Counter(x["outcome"] for x in events)),
                    dispatch=middle([x["submitted"]-x["alert"] for x in moved]),
                    response=middle([x["entered"][x["idx"]]-x["alert"] for x in moved]))
        if m!=target:
            out["vs_"+m]=compare(rows,m,target)
    return out

def evaluate(start=0,variants=modes,margins=None,target="move"):
    a,b=[load(k,variants,margins) for k in (start,start+1)]
    return {k:summarize(v,variants,target) for k,v in (("all",a+b),("first",a),("repeat",b),
        ("sales",[r for r in a+b if r["domain"]=="sales"]),("compression",[r for r in a+b if r["domain"]=="compression"]))}

def save(out,name):
    p=root/name
    if "--verify" in sys.argv:
        assert json.loads(p.read_text())==out
        print("Verified",name)
    else:
        p.write_text(json.dumps(out,indent=2))
        print(out["all"])
        for k,v in out.items():
            print(k,[(m,r["stalls"],round(r["mean"],3),r["outcomes"]) for m,r in v.items() if "n" in r])

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    save(evaluate(),"summary.json")
