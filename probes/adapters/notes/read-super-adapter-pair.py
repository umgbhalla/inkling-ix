
import json,sys,math,random
from pathlib import Path
R=Path(sys.argv[1]); L=lambda b,h,p,t:{(x:=json.loads(l))['task']:x for l in open(R/f"{b}_{h}_{p}-{t}.jsonl")}
def sign(a,b):
    n=a+b;k=min(a,b)
    return 1.0 if n==0 else min(1,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
B=['sbp-hard51','tb21-full'];H=['pi','hermes','opencode']
def cmp(p1,t1,p2,t2):
    print(f"\n## {p1}/{t1} minus {p2}/{t2}")
    tw=tl=0;clus={};ms=[]
    for b in B:
        bw=bl=bn=0
        for h in H:
            x=L(b,h,p1,t1);y=L(b,h,p2,t2)
            T=[t for t in x if t in y and x[t]['reward'] is not None and y[t]['reward'] is not None]
            X=[float(x[t]['reward']>=1) for t in T];Y=[float(y[t]['reward']>=1) for t in T]
            d=[i-j for i,j in zip(X,Y)];n=len(d);m=sum(d)/n;sd=math.sqrt(sum((v-m)**2 for v in d)/(n-1)/n)
            w=d.count(1.0);l=d.count(-1.0);bw+=w;bl+=l;bn+=n
            for t,v in zip(T,d): clus.setdefault((b,t),[]).append((h,v))
            ms.append(m)
            print(f"{b:11}{h:9} n={n} {100*sum(X)/n:.1f} vs {100*sum(Y)/n:.1f} diff {100*m:+.1f} +-{196*sd:.1f} won {w} lost {l} p={sign(w,l):.3g}")
        print(f"  {b} pooled won {bw} lost {bl} p={sign(bw,bl):.3g}"); tw+=bw;tl+=bl
    rnd=random.Random(0);bs=[]
    K={b:[k for k in clus if k[0]==b] for b in B}
    for _ in range(4000):
        c={}
        for b in B:
            for k in rnd.choices(K[b],k=len(K[b])):
                for h,v in clus[k]: 
                    s=c.setdefault((b,h),[0,0]);s[0]+=v;s[1]+=1
        bs.append(sum(s/n for s,n in c.values())/len(c))
    bs.sort()
    print(f"  ALL won {tw} lost {tl} sign p={tw and sign(tw,tl):.3g}; mean of six {100*sum(ms)/6:+.1f} points, task-cluster bootstrap 95% [{100*bs[100]:+.1f},{100*bs[3899]:+.1f}]")
N='no-think';T='think'
cmp('final-half',N,'specialist',N);cmp('final-half',N,'base',N);cmp('specialist',N,'base',N)
cmp('final-half',T,'specialist',T);cmp('final-half',T,'base',T);cmp('specialist',T,'base',T)
cmp('final-third',N,'final-half',N);cmp('final-pi1',N,'final-half',N);cmp('final-third',N,'specialist',N);cmp('final-pi1',N,'specialist',N);cmp('final-third',N,'base',N);cmp('final-pi1',N,'base',N)
