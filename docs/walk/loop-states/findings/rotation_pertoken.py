# per-token follow-up for lens rotation: c12 by position bin, partial Spearman(c12, nll | log pos), rep-copy dump.
# usage: python -I rotation_pertoken.py findings/rotation.json
import json,numpy as np,sys
J=json.load(open(sys.argv[1]))
def rk(a): return np.argsort(np.argsort(a)).astype(float)
for t,R in J.items():
  if t.startswith('_'): continue
  P=R['per_token']; sk={s[0] for s in R['sinks']}
  rows=[p for p in P if p[0] not in sk]
  pos=np.array([p[0] for p in rows],float); c12=np.array([p[3] for p in rows]); b2=np.array([p[4] for p in rows])
  bins=[(1,16),(16,32),(32,64)]
  bm=[ (round(float(np.median(c12[(pos>=a)&(pos<b)])),3) if ((pos>=a)&(pos<b)).any() else None) for a,b in bins]
  ok=np.array([p[5] is not None for p in rows]); L=np.array([p[5] if p[5] is not None else np.nan for p in rows])
  # partial spearman c12~nll | log pos
  x,yv,z=rk(c12[ok]),rk(L[ok]),rk(np.log(pos[ok]))
  def res(a,b): A=np.c_[np.ones_like(b),b]; return a-A@np.linalg.lstsq(A,a,rcond=None)[0]
  pc=np.corrcoef(res(x,z),res(yv,z))[0,1]
  print(t,'c12 med by pos bins',bm,'| partial sp(c12,nll|pos) %.2f'%pc,'| B2stepcos by bins',[round(float(np.median(b2[(pos>=a)&(pos<b)])),3) if ((pos>=a)&(pos<b)).any() else None for a,b in bins])
R=J['t5_rep64']; P=R['per_token']
print([ (p[0],p[1],p[3],p[5]) for p in P])
