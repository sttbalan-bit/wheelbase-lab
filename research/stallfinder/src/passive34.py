from collections import deque
from statistics import median

class Passive:
    def __init__(self,limit,n,shadow=False):
        self.limit=limit
        self.shadow=shadow
        self.history=deque(maxlen=16)
        self.costs=deque(maxlen=6)
        self.floor=.5 if n==2 else .25
        self.pause=0

    def choose(self):
        cost=max(self.floor,median(self.costs)) if self.costs else self.floor
        margin=max(1.5,2*cost)
        tail=[v-margin for v in self.history if v>margin]
        benefit=sum(tail)/max(1,len(self.history))
        armed=(not self.pause and len(self.history)>=8 and len(tail)>=2
               and benefit>cost*len(tail)/len(self.history)+.05)
        return dict(action=('watch' if self.shadow else 'move') if armed else 'linux',
                    margin=margin,benefit=benefit,cost=cost)

    def observe(self,x):
        if x['outcome'] in ('moved','fallback'):
            self.costs.append(max(0,x['entered'][x['idx']]-x['alert']))
            self.pause=3
            return
        self.pause=max(0,self.pause-1)
        a,b=[t-s for t,s in zip(x['entered'],x['sent'])]
        self.history.append(max(0,min(abs(a-b),x['wait']-self.limit)))
