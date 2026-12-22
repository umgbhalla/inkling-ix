# Optimistic price of chained drafting (ASD) over DFlash2 rounds. Block 2+ drafts as well as block 1.
import random
STEP=[15.1,20.2,24.0,27.7,31.2,34.5,38.0,40.8]  # [M] Draft.swift, 1..8 tokens
def C(n,slope):                                   # joint width beyond 8: linear at slope ms/token
    return STEP[n-1] if n<=8 else STEP[7]+slope*(n-8)
D=3.71                                            # [M] draft ms
def sim(a_mean,conc,w,n,eta,b,g,sh,slope,N=6000,seed=1):
    # a: guess right given all before right. b: loop 1 agrees with a right guess. g: loop 1 names the right token when guess is wrong
    r=random.Random(seed); T=ms=0.
    for _ in range(N):
        a=r.betavariate(a_mean*conc,(1-a_mean)*conc) if conc else a_mean
        alive=True; joint=0; tok=0; cost=0.
        for blk in range(n):
            cost+=D+(sh*C(w+1,slope) if n>1 else 0)
            k=0; right=True; c=0; good=0; cont=True; anchor_ok=True
            while k<w:
                ok = right and r.random()<a
                if ok:
                    good+=1
                    if cont:
                        if r.random()<b: c+=1
                        else: cont=False; anchor_ok=False
                else:
                    if right and cont: anchor_ok = r.random()<g
                    right=False; cont=False
                k+=1
            if cont: anchor_ok = r.random()<max(b,g)      # bonus token
            stop = c<eta or blk==n-1
            if stop:
                joint+=w+1
                if alive: tok+=good+1
                break
            joint+=c+1
            if alive: tok+=c+1
            alive = alive and anchor_ok
        cost += (1.125-sh)*C(joint,slope) if n>1 else C(w+1,slope)   # 24+30 visits = 54/48
        T+=tok; ms+=cost
    return 1000*T/ms
def best(a,conc,ns,b,g,sh,slope):
    return max((sim(a,conc,w,n,e,b,g,sh,slope),w,n,e) for n in ns for w in (2,3,4,5,6,7) for e in ((1,) if n==1 else (1,2,3,4,6)) if e<=w)
for name,b,g in (("loop 1 always right",1,1),("optimistic 0.96/0.75",.96,.75),("near measured 0.92/0.60",.92,.60)):
  for sh in (.5,.4):
    for slope in (3.6,2.5):
      row=[]
      for a,conc in ((.6,3),(.75,3),(.85,3),(.92,3)):
        p=best(a,conc,(1,),b,g,sh,slope); q=best(a,conc,(2,3,4),b,g,sh,slope)
        row.append(f"a={a}: {p[0]:.0f}->{q[0]:.0f} ({100*(q[0]/p[0]-1):+.0f}% w{q[1]} n{q[2]})")
      print(name,f"shallow={sh} slope={slope} |"," | ".join(row))
