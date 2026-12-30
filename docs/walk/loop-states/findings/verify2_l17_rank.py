
# adversarial verifier 2: independent recomputation for lenses l17-export and rank (numpy only, token 0 dropped)
import numpy as np, json, struct, sys
R='/Users/umang/.claude/jobs/4e80c85d/tmp/runs/'
tags=['test16','t6_test16bos','t1_prose64','t2_code64','t3_chat64','t4_num64','t5_rep64']
def cosr(a,b): return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-30)
med=lambda x: float(np.median(x))
out={}
bound={6,18,30,42,0}  # partial starts (block borders) + visit 0
for t in tags:
  z=np.load(R+t+'.npz'); g=lambda v,n: z['%02d.%s'%(v,n)][1:].astype(np.float64)
  o={}
  # identity partial_out = partial_in + A + F ?
  e=[float(np.abs(g(v,'partial_in')+g(v,'A')+g(v,'F')-g(v,'partial_out')).max()/np.abs(g(v,'partial_out')).max()) for v in (17,29,41,47)]
  o['idres_maxrel']=max(e)
  cs={}
  for v in range(48):
    if v in bound: continue
    c=g(v,'A')+g(v,'F'); cs[v]=med(cosr(c,g(v,'partial_in')))
  o['cos41']=cs[41]; o['cos17']=cs[17]; o['cos29']=cs[29]
  rest=sorted(((c,v) for v,c in cs.items() if v!=41)); o['next_lowest']=rest[:3]
  c41=g(41,'A')+g(41,'F'); pin=g(41,'partial_in')
  o['tok_frac_abs_lt0.2']=float((np.abs(cosr(c41,pin))<0.2).mean())
  o['ratio41']=med(np.linalg.norm(c41,axis=-1)/np.linalg.norm(pin,axis=-1))
  c29=g(29,'A')+g(29,'F'); o['cos_c29_c41']=med(cosr(c29,c41))
  b32=g(41,'partial_out'); o['energy_share41']=med((c41**2).sum(-1)/(b32**2).sum(-1))
  o['pout_p1p2']={L:round(med(cosr(g(L+12,'partial_out'),g(L+24,'partial_out'))),3) for L in range(6,18)}
  def ov(a,b):
    A=z['%02d.ids'%a][1:]; B=z['%02d.ids'%b][1:]
    return float(np.mean([len(set(x)&set(y)) for x,y in zip(A,B)]))
  o['ov17_p1p2']=ov(29,41); o['ov17_p0p2']=ov(17,41); o['ov17_p0p1']=ov(17,29)
  o['ov_other_p1p2']={L:round(ov(L+12,L+24),2) for L in range(6,17)}
  o['distinct17']=[len(set(z['%02d.ids'%v][1:].ravel())) for v in (17,29,41)]
  # cross-token overlap at 17/29/41 vs others (mean over token pairs)
  def xt(v):
    A=[set(x) for x in z['%02d.ids'%v][1:]]; n=len(A)
    return float(np.mean([len(A[i]&A[j]) for i in range(n) for j in range(i+1,n)]))
  o['xtok']={v:round(xt(v),2) for v in (17,29,41,11,23,35,16,28,40,13,25,37)}
  out[t]=o
  print(t,json.dumps(o))
# ---- rank checks ----
def pr(X):
  s2=np.linalg.svd(X,compute_uv=False)**2; e=s2/s2.sum(); c=np.cumsum(e)
  return dict(PR=round(float(s2.sum()**2/(s2**2).sum()),1),r90=int(np.searchsorted(c,0.9)+1),r99=int(np.searchsorted(c,0.99)+1),top1=round(float(e[0]),3))
rt=tags[1:]
S={}
for t in rt:
  z=np.load(R+t+'.npz'); g=lambda v,n: z['%02d.%s'%(v,n)][1:].astype(np.float64)
  d={'x0':g(0,'partial_in'),'f40':g(40,'partial_out'),'f46':g(46,'partial_out'),'y':z['y'][1:].astype(np.float64),'B4':g(47,'partial_out')}
  for p in range(3): d['B3^%d'%p]=g(17+12*p,'partial_out'); d['B2^%d'%p]=g(11+12*p,'partial_out')
  S[t]=d
rk={}
for s in S[rt[0]]:
  X=np.concatenate([S[t][s] for t in rt]); N=len(X)
  Xg=X-X.mean(0); Xp=np.concatenate([S[t][s]-S[t][s].mean(0) for t in rt])
  rk[s]=dict(N=N,meanShare=round(float(1-(Xg**2).sum()/(X**2).sum()),3),uncent=pr(X),globalC=pr(Xg),perTextC=pr(Xp),
    perText={t:pr(S[t][s]-S[t][s].mean(0)) for t in rt})
  print(s,json.dumps({k:v for k,v in rk[s].items() if k!='perText'}),{t[:6]:(v['PR'],v['r90'],v['top1']) for t,v in rk[s]['perText'].items()})
# random-subsample check of N dependence for B3^2 / f40
rng=np.random.default_rng(0)
for s in ['B3^2','f40','B3^1']:
  X=np.concatenate([S[t][s] for t in rt]); 
  print('Ndep',s,[ (n,pr((lambda Y:Y-Y.mean(0))(X[rng.choice(len(X),n,replace=False)]))['PR']) for n in (60,150,303)])
json.dump(dict(l17=out,rank=rk),open(sys.argv[1],'w'),indent=1,default=str)
