"""Frozen empirical interference estimates for a two-input dependency."""
from statistics import median

def cell(placement,pair,band):
    if placement not in ("shared","separate") or band not in ("near","large"):
        raise ValueError("invalid placement or size band")
    if not isinstance(pair,str) or len(pair)!=2 or any(k not in "PSZ" for k in pair):
        raise ValueError("expected two workload codes P, S or Z")
    return "/".join((placement,"".join(sorted(pair)),band))

def train(rows):
    groups={}
    for r in rows:
        key=cell(r["placement"],r["pair"],r["band"])
        groups.setdefault(key,[]).append(r["runs"])
    if not groups:
        raise ValueError("empty calibration")
    model={}
    for key,g in groups.items():
        def waits(mode):
            return [v[mode]["wait"] for v in g]
        s,p=waits("serial"),waits("parallel")
        sc=sum(x>=10 for x in s)
        pc=sum(x>=10 for x in p)
        harm=sum(a<10<=b for a,b in zip(s,p))
        slow=median(p)>=1.05*median(s)
        model[key]=dict(n=len(g),harm=harm,risk=harm/len(g),serial_stalls=sc,parallel_stalls=pc,
                        action="serial" if pc>sc or (pc==sc and slow) else "parallel")
    return model

def predict(model,placement,pair,band):
    key=cell(placement,pair,band)
    if key not in model:
        raise ValueError("uncalibrated workload")
    a=model[key]
    return dict(action=a["action"],risk=a["risk"],flag=a["risk"]>=.25)


def category(placement,pair,band):
    cell(placement,pair,band)
    return band+("/native" if placement=="separate" and "P" not in pair else "/other")


def pooled(rows):
    def harm(r):
        return int(r["runs"]["serial"]["wait"]<10<=r["runs"]["parallel"]["wait"])
    if not rows:
        raise ValueError("empty calibration")
    prior=sum(map(harm,rows))/len(rows)
    groups={}
    for r in rows:
        key=category(r["placement"],r["pair"],r["band"])
        groups.setdefault(key,[]).append(harm(r))
    return dict(prior=prior,rates={k:(sum(v)+prior)/(len(v)+1) for k,v in groups.items()})


def recommend(model,placement,pair,band):
    key=category(placement,pair,band)
    if key not in model["rates"]:
        raise ValueError("uncalibrated workload")
    risk=model["rates"][key]
    return dict(action="parallel" if key.endswith("/native") else "serial",
                risk=risk,flag=risk>1.5*model["prior"])
