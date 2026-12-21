
import struct, json
import numpy as np
F="/Users/umang/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors"
f=open(F,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
k=[q for q in h if q.endswith("unembed.weight")][0]; a,b=h[k]["data_offsets"]
rng=np.random.default_rng(0); rows=200058; D=2304
mm=np.memmap(F,np.uint16,"r",offset=base+a,shape=(201024,D))
def fl(u): return (u.astype(np.uint32)<<16).view(np.float32)
W=fl(np.asarray(mm[:rows])); nr=np.linalg.norm(W,axis=1)
print("row norm pct 1/50/99",np.percentile(nr,[1,50,99]).round(3))
def q(W,bits,B=32):
    X=W.reshape(-1,B); m=np.abs(X).max(1,keepdims=True); L=2**(bits-1)-1; s=np.where(m>0,m/L,1); return (np.rint(X/s)*s).astype(np.float32).reshape(W.shape)
S={}
for bits in (3,4,5,6):
    Q=np.empty_like(W)
    for i in range(0,rows,20000): Q[i:i+20000]=q(W[i:i+20000],bits)
    e=np.linalg.norm(W-Q,axis=1); S[bits]=(Q,e); print(bits,"bits: GB",round(rows*D*(bits+8/32)/8/1e9,3),"rel err median/p99",np.percentile(e/nr,[50,99]).round(4))
# synthetic hidden states: h = c*unit(w_t)+sqrt(1-c^2)*noise, for several alignments c. PROXY ONLY, not model activations.
for c in (0.15,0.25,0.4,0.6):
    t=rng.integers(0,rows,24); u=W[t]/nr[t][:,None]; z=rng.standard_normal((24,D)).astype(np.float32); z-= (z*u).sum(1,keepdims=True)*u; z/=np.linalg.norm(z,axis=1,keepdims=True)
    H=(c*u+np.sqrt(1-c*c)*z).astype(np.float32)
    ex=H@W.T; out=[]
    for bits in (3,4,5,6):
        Q,e=S[bits]; s=H@Q.T; lo=(s-e).max(1); cand=((s+e)>=lo[:,None]).sum(1); ok=all(((s+e)>=lo[:,None])[i,ex[i].argmax()] for i in range(24))
        out.append((bits,int(np.median(cand)),int(cand.max()),ok))
    print("align",c,"(bits, median candidates, max, true argmax kept)",out)
