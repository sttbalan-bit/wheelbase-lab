"""SQLite aggregation with a separate Python reference calculated outside timing."""
import threading,sqlite3,time,functools
local=threading.local()
limit=100000

def sales(i):
    return (i%13,(i*73)%1500+25,(i*19)%7+1)

def prepare():
    db=sqlite3.connect(":memory:")
    db.execute("create table sales(region integer, price integer, qty integer)")
    db.executemany("insert into sales values(?,?,?)",(sales(i) for i in range(limit)))
    db.commit()
    local.db=db

def query(n):
    return local.db.execute("select region,count(*),sum(price*qty) from sales where rowid<=? group by region order by region",(n,)).fetchall()

@functools.lru_cache(maxsize=4096)
def reference(n):
    assert 13<=n<=limit
    count=[0]*13
    total=[0]*13
    for i in range(n):
        region,price,qty=sales(i)
        count[region]+=1
        total[region]+=price*qty
    return [(i,count[i],total[i]) for i in range(13)]

def work(k,n,delay,client):
    t=time.perf_counter_ns
    cpu=time.thread_time_ns
    a=t()
    v=cpu()
    if delay:
        token=bytes([delay])
        client.sendall(token)
        assert client.recv(1)==token
    u=cpu()
    c=t()
    result=query(n)
    e=t()
    end=cpu()
    return (a,c,e,end-v,end-u),result
