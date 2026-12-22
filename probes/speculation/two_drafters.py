"""Replay: run two published drafters each round and check the line that promises more. usage: two_drafters.py DIR

DIR holds c-TEXT.full (ids), c-TEXT.p (prompt length) and c-{rh,in}-TEXT.d (`ix draft` output). Confidence tables come from the other texts.
"""
import sys
from bisect import bisect_right
D=sys.argv[1]+'/'
C=(14.26,20.48,23.05,25.23,28.10,30.41,32.63,35.29); G=(0.2,.3,.4,.5,.6,.7,.8,.9,.95,.98)
OLD=(15.1,20.2,24.0,27.7,31.2,34.5,38.0,40.8)
T=("code","prose","tracegsm","tracemath","chat"); X={}
for t in T:
    full=list(map(int,open(D+f'c-{t}.full').read().split())); p=int(open(D+f'c-{t}.p').read()); r={}
    for n in('rh','in'):
        for l in open(D+f'c-{n}-{t}.d'):
            v=l.split(); k=int(v[0])
            if p<=k<len(full)-8:
                g=list(map(int,v[1:8])); h=0
                while h<7 and g[h]==full[k+1+h]: h+=1
                r.setdefault(k,{})[n]=(g,list(map(float,v[8:15])),h)
    X[t]=(p,len(full)-8,r)
def table(n,skip):
    ok=[1]*11; al=[2]*11
    for t in T:
        if t==skip: continue
        for d in X[t][2].values():
            g,c,h=d[n]
            for i in range(7):
                b=bisect_right(G,c[i]); al[b]+=1
                if i>=h: break
                ok[b]+=1
    return [a/b for a,b in zip(ok,al)]
def probs(c,R):
    o=[];q=1.
    for x in c: q*=R[bisect_right(G,x)]; o.append(q)
    return o
def width(P,cost,draft):
    best=(1/cost[0],0); e=1.
    for k,q in enumerate(P,1):
        e+=q; best=max(best,(e/(draft+cost[k]),k))
    return best
def run(mode,skip_t,host=1.5):
    p,end,r=X[skip_t]; R={n:table(n,skip_t) for n in('rh','in')}
    k=p; ms=tok=0.
    while k<end:
        d=r[k]
        if mode=='rh' or mode=='in' or mode=='rh-oldcost':
            n=mode[:2]; dr=2.45 if n=='rh' else 3.3
            _,w=width(probs(d[n][1],R[n]),OLD if mode=='rh-oldcost' else C,dr+host); h=d[n][2]
        else:
            dr=2.45+3.3; a={n:probs(d[n][1],R[n]) for n in d}
            if mode=='both-oracle': n=max(d,key=lambda n:d[n][2]); h=d[n][2]; w=max(h,width(a[n],C,dr+host)[1]) if h else 0; w=h
            else:
                if mode=='both-agree':   # agreement raises, disagreement lowers trust in the shared prefix
                    s=0
                    while s<7 and d['rh'][0][s]==d['in'][0][s]: s+=1
                    for n in a: a[n]=[1-(1-q)*(.5) if i<s else q for i,q in enumerate(a[n])]
                n=max(d,key=lambda n:width(a[n],C,dr+host)); w=width(a[n],C,dr+host)[1]; h=d[n][2]
        g=min(h,w)+1; k+=g; tok+=g; ms+=dr+host+C[w]
    return tok,ms
base=None
for m in('rh','rh-oldcost','in','both','both-agree','both-oracle'):
    rs=[run(m,t) for t in T]; tot=1000*sum(a for a,_ in rs)/sum(b for _,b in rs); base=base or tot
    print(f'{m:12s} {tot:6.1f} tok/s {100*(tot/base-1):+5.1f}%  ',' '.join(f'{t}:{1000*a/b:.0f}' for t,(a,b) in zip(T,rs)))
N=E=RH=IN=0
for t in T:
    for d in X[t][2].values():
        N+=1; E+=max(d['rh'][2],d['in'][2]); RH+=d['rh'][2]; IN+=d['in'][2]
print('kept+1 per check, all 7 checked: rh',round(1+RH/N,2),'in',round(1+IN/N,2),'better of both',round(1+E/N,2),'positions',N)
