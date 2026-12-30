
import sys, numpy as np
d = np.load(sys.argv[1])
P = lambda v, n: d[f"{v:02d}.{n}"].astype(np.float64)
tok = d["tokens"]; y = d["y"].astype(np.float64)
print("tokens", tok.tolist(), "y", y.shape, "layers", [int(d[f"{v:02d}.layer"]) for v in range(48)])
def rms(x): return np.sqrt((x**2).mean(-1))
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
def rel(a,b): return np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)
def s(x, skip0=True):
    x=np.asarray(x); a=x[1:] if skip0 else x
    return f"mean {a.mean():.3f} min {a.min():.3f} max {a.max():.3f} | t0 {x[0]:.3f}"
# consistency
for v in (5,23,41): print("pin==pout(v-1)", v, np.abs(P(v,'partial_in')-P(v-1,'partial_out')).max())
x0 = P(0,'partial_in')
T = {f"in{v}": P(v,'partial_in') for v in (5,23,41)}
R = {"x0": x0, "out40": P(40,'partial_out'), "out41": P(41,'partial_out'), "out46": P(46,'partial_out'), "y": y}
print("== rms per token (t>=1 summary, t0 separate)")
for k,x in {**T, **R}.items(): print(k, s(rms(x)))
print("== incoai tap pair cosines")
for a,b in (("in5","in23"),("in5","in41"),("in23","in41")): print(a,b, s(cos(T[a],T[b])))
print("== tap vs x0 / y")
for k,x in {**T, **{k:R[k] for k in ('out40','out41','out46')}}.items(): print(k, "cos x0", s(cos(x,x0)), "|| cos y", s(cos(x,y)))
print("== same layer across passes (partial_in of L11: visits 11,23,41; L5 visit 5)")
for a,b in ((23,11),(41,11),(41,23),(35,17+6)):
    pass
for a,b in ((23,11),(41,11),(41,23)):
    A,B=P(a,'partial_in'),P(b,'partial_in'); print(f"in{a} vs in{b}: cos", s(cos(A,B)), "rel", s(rel(A,B)), "rms ratio", s(rms(A)/rms(B)))
for a,b in ((41,29),(41,17),(29,17)):
    A,B=P(a,'partial_out'),P(b,'partial_out'); print(f"out{a} vs out{b} (B2 of pass): cos", s(cos(A,B)), "rel", s(rel(A,B)))
print("== pass-to-pass at every core layer: mean rel diff partial_in (t>=1), p1 vs p0, p2 vs p1")
row=[]
for l in range(6,18):
    v0,v1,v2=l,l+12,l+24
    row.append((l, rel(P(v1,'partial_in'),P(v0,'partial_in'))[1:].mean(), rel(P(v2,'partial_in'),P(v1,'partial_in'))[1:].mean()))
for r in row: print("L%d p1/p0 %.3f p2/p1 %.3f"%r)
print("== final y vs pass outputs: cos(y, out17/out29/out41/out47)")
for v in (17,29,41,47): print(v, s(cos(P(v,'partial_out'),y)))
print("== visit-41 contribution: rms(A+F at 41)/rms(in41)", s(rms(P(41,'A')+P(41,'F'))/rms(T['in41'])))
print("== visit-5 contribution: rms(A+F at 5)/rms(in5)", s(rms(P(5,'A')+P(5,'F'))/rms(T['in5'])))
print("== prelude out5 vs in5 cos", s(cos(P(5,'partial_out'),T['in5'])))
print("== token anisotropy: mean pairwise cos across tokens 1..15")
for k,x in {**T, **R}.items():
    z=x[1:]/np.linalg.norm(x[1:],axis=-1,keepdims=True); c=z@z.T; n=len(z); print(k, "%.3f"%((c.sum()-n)/(n*n-n)))
print("== top-|mean| channel share (massive activations): max|x|/rms per tap, t>=1")
for k,x in {**T, **R}.items(): print(k, s(np.abs(x).max(-1)/rms(x)), "argmax chans", np.bincount(np.abs(x[1:]).argmax(-1)).argmax())
print("== per-token detail in23 vs in11 cos, in41 vs in23 cos")
print(np.round(cos(T['in23'],P(11,'partial_in')),3).tolist()); print(np.round(cos(T['in41'],T['in23']),3).tolist())
print("== per-token rel in41 vs in23"); print(np.round(rel(T['in41'],T['in23']),3).tolist())
