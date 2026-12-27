"""Read-only Linux logical CPU pressure estimates for three candidate lanes."""
from pathlib import Path
from time import sleep,perf_counter_ns
import math

def parse(text,cpus):
    if len(cpus)!=3 or len(set(cpus))!=3 or any(type(i)!=int or i<0 for i in cpus):
        raise ValueError("three distinct logical CPU ids required")
    data={}
    wanted={"cpu"+str(i) for i in cpus}
    for line in text.splitlines():
        fields=line.split()
        if not fields or fields[0] not in wanted:
            continue
        vals=list(map(int,fields[1:9]))
        if len(vals)!=8 or min(vals)<0 or fields[0] in data:
            raise ValueError("invalid CPU counters")
        data[fields[0]]=(sum(vals),vals[3]+vals[4])
    if len(data)!=3:
        raise ValueError("CPU unavailable")
    return [data["cpu"+str(i)] for i in cpus]

def fractions(before,after):
    if len(before)!=3 or len(after)!=3:
        raise ValueError("three lanes required")
    result=[]
    for (a,b),(c,d) in zip(before,after):
        elapsed=c-a
        idle=d-b
        result.append(None if elapsed<=0 or not 0<=idle<=elapsed else 1-idle/elapsed)
    return result

def select(load):
    if len(load)!=3 or any(v is not None and (not math.isfinite(v) or not 0<=v<=1) for v in load):
        raise ValueError("invalid busy fraction")
    if None in load:
        return dict(status="unknown",hot=None,lanes=[0,1])
    index=max(range(3),key=lambda i:load[i])
    hot=index if load[index]>=.60 else None
    return dict(status="busy" if hot is not None else "quiet",hot=hot,
                lanes=[i for i in range(3) if i!=hot][:2])

def sample(cpus,ms=60):
    if not 1<=ms<=1000:
        raise ValueError("window outside 1–1000 ms")
    start=perf_counter_ns()
    a=parse(Path("/proc/stat").read_text(),cpus)
    sleep(ms/1000)
    b=parse(Path("/proc/stat").read_text(),cpus)
    load=fractions(a,b)
    return dict(before=a,after=b,load=load,choice=select(load),elapsed=(perf_counter_ns()-start)/1e6)


class Passive:
    """For CPU-bound tasks only. Infer a busy lane from prior wall/CPU gaps."""
    def __init__(self):
        self.avoid=None
        self.remaining=0

    def lanes(self):
        return [i for i in range(3) if i!=self.avoid][:2]

    def observe(self,lanes,records):
        if lanes!=self.lanes() or len(records)!=2:
            raise ValueError("mismatched pair")
        loss=[]
        for start,end,cpu in records:
            if not all(math.isfinite(x) for x in (start,end,cpu)) or start<0 or end<start or cpu<0:
                raise ValueError("invalid timing")
            elapsed=end-start
            loss.append(1-cpu/elapsed if elapsed>=2 else 0.)
        worst=loss.index(max(loss))
        if loss[worst]>=.28 and loss[worst]-min(loss)>=.15:
            self.avoid=lanes[worst]
            self.remaining=4
        elif self.remaining:
            self.remaining-=1
            if not self.remaining:
                self.avoid=None
