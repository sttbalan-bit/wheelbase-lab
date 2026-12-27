"""Repeated paired calibration. Predictions require only predeclared metadata."""
from statistics import median
from .interference import cell
import math

def key(placement,pair,band,pressure):
    if pressure not in ("quiet","load"):
        raise ValueError("unknown pressure")
    return pressure+"/"+cell(placement,pair,band)

def fit(rows):
    groups={}
    for r in rows:
        k=key(r["placement"],r["pair"],r["band"],r["pressure"])
        s,p=(r["runs"][m]["wait"] for m in ("serial","parallel"))
        if any(not math.isfinite(x) or x<0 for x in (s,p)):
            raise ValueError("invalid wait")
        groups.setdefault(k,[]).append((s,p))
    if not groups or any(len(g)<4 for g in groups.values()):
        raise ValueError("need at least four pairs per category")
    out={}
    for k,g in groups.items():
        n=len(g)
        sc=sum(s>=10 for s,p in g)
        pc=sum(p>=10 for s,p in g)
        harm=sum(s<10<=p for s,p in g)
        delta=median(p-s for s,p in g)
        out[k]=dict(n=n,serial=(sc+.5)/(n+1),parallel=(pc+.5)/(n+1),
                    harm=(harm+.5)/(n+1),delta=delta,
                    action="serial" if (pc-sc)/(n+1)>=.15 and delta>.5 else "parallel")
    return out

def estimate(model,placement,pair,band,pressure):
    k=key(placement,pair,band,pressure)
    if k not in model:
        raise ValueError("uncalibrated category")
    return dict(model[k])
