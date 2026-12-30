
import sys, numpy as np
d = np.load(sys.argv[1])
P = lambda v, n: d[f"{v:02d}.{n}"].astype(np.float64)
y = d["y"].astype(np.float64); x0=P(0,'partial_in')
def rms(x): return np.sqrt((x**2).mean(-1))
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
def rel(a,b): return np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)
def s(x):
    x=np.asarray(x); a=x[1:]; return f"{a.mean():.3f} [{a.min():.3f},{a.max():.3f}] t0 {x[0]:.3f}"
def cmp(a,b,n='partial_in'):
    A,B=P(a,n),P(b,n); print(f"{n} {a} vs {b}: cos {s(cos(A,B))} rel {s(rel(A,B))} rmsratio {s(rms(A)/rms(B))}")
print("L11 input across passes"); cmp(23,11); cmp(35,23); cmp(35,11)
print("L17 input across passes"); cmp(29,17); cmp(41,29); cmp(41,17)
print("L5 input vs L11/L17 inputs pass0 (same block position)"); cmp(11,5); cmp(17,11)
print("B2 (out L11) across passes"); cmp(23,11,'partial_out'); cmp(35,23,'partial_out')
print("B3 (out L17) across passes"); cmp(29,17,'partial_out'); cmp(41,29,'partial_out')
print("tap 41 vs B2 of pass2 (out35) and L23 input(in47)"); 
for a,b in ((P(41,'partial_in'),P(35,'partial_out')),(P(41,'partial_in'),P(47,'partial_in')),(P(41,'partial_out'),P(47,'partial_in'))): print(s(cos(a,b)))
print("contribution of the tapped global visit itself: rms(A+F)/rms(partial_in), cos(A+F, partial_in)")
for v in (5,23,41,47):
    c=P(v,'A')+P(v,'F'); i=P(v,'partial_in'); print(v, s(rms(c)/rms(i)), s(cos(c,i)))
print("relative size of A vs F at taps"); 
for v in (5,23,41): print(v, "rmsA", s(rms(P(v,'A'))), "rmsF", s(rms(P(v,'F'))))
print("q/k/v changes at tap visits vs pass0 same layer: rel diff of k (cache), cos")
for a,b in ((23,11),(41,29),(41,17)):
    for n in ('in_q','in_k','in_v','k','v','moe_x'):
        A,B=P(a,n).reshape(16,-1),P(b,n).reshape(16,-1); print(a,b,n,"cos",s(cos(A,B)))
print("expert overlap between tap visit and same layer earlier pass (of 8)")
for a,b in ((23,11),(41,29),(35,23)):
    ia,ib=d[f"{a:02d}.ids"],d[f"{b:02d}.ids"]; ov=[len(set(ia[t])&set(ib[t])) for t in range(16)]; print(a,b,ov, np.mean(ov[1:]))
print("in41 per-token cos vs in29:", np.round(cos(P(41,'partial_in'),P(29,'partial_in')),3).tolist())
print("in23 per-token cos vs in11:", np.round(cos(P(23,'partial_in'),P(11,'partial_in')),3).tolist())
print("conditioning: SVD energy of stacked taps [x0,in5,in23,in41,y] per token, effective rank (participation ratio) mean")
pr=[]
for t in range(1,16):
    M=np.stack([x/np.linalg.norm(x) for x in (x0[t],P(5,'partial_in')[t],P(23,'partial_in')[t],P(41,'partial_in')[t],y[t])]); sv=np.linalg.svd(M,compute_uv=False)**2; pr.append(sv.sum()**2/(sv**2).sum())
print("PR of 5 unit taps", np.mean(pr), "(5 = orthogonal, 1 = identical)")
