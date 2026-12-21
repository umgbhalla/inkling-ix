
import struct, json, sys
import numpy as np
from weight_stats import bf16_histograms
F="/Users/umang/models/Inkling-2-Mini-Base/model-00001-of-00001.safetensors"
f=open(F,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
def H(c): 
    c=c[c>0].astype(float); p=c/c.sum(); return float(-(p*np.log2(p)).sum())
def rd(k,dt): 
    a,b=h[k]["data_offsets"]; f.seek(base+a); return np.frombuffer(f.read(b-a),dt)
import re, collections
mult=lambda l: 3 if 6<=l<18 else 1
agg=collections.OrderedDict()
tot=dict(raw=0,ent=0,joint=0,blk=0)
for k,v in h.items():
    if k=="__metadata__" or v["dtype"]!="BF16" or "visual" in k or "embed.weight" in k and "unembed" not in k: continue
    a,b=v["data_offsets"]
    if b-a<1_000_000: continue
    m=re.search(r"layers\.(\d+)",k); w=mult(int(m.group(1))) if m else 1
    x = rd(k, np.uint16)
    exponents, joint = bf16_histograms(x)
    bits_exp = H(exponents)
    bits_joint = H(joint)
    # simple GPU-friendly block code: 64 weights, 8-bit max exponent + 3-bit width, w bits per exponent offset, 8 bits sign+mantissa
    t=x[:x.size//64*64].reshape(-1,64); eb=((t>>7)&0xff).astype(np.int32); r=eb.max(1)-eb.min(1); wd=np.ceil(np.log2(r+1)); bl=(8+4+64*(wd+8)).mean()/64
    raw=(b-a)*w
    for kk,val in (("raw",16),("ent",8+bits_exp),("joint",bits_joint),("blk",bl)): tot[kk]+=raw*val/16
    nm=re.sub(r"layers\.\d+","layers.N",k); g=agg.setdefault(nm,[0,0,0,0,0]); g[0]+=raw; g[1]+=raw*(8+bits_exp); g[2]+=raw*bits_joint; g[3]+=raw*bl
print("group GB/token(with loop repeats) exp-entropy-bits joint-entropy-bits block-code-bits")
for k,g in sorted(agg.items(),key=lambda t:-t[1][0]): print(f"{k} {g[0]/1e9:.3f} {g[1]/g[0]:.2f} {g[2]/g[0]:.2f} {g[3]/g[0]:.2f}")
print({k:round(v/1e9,4) for k,v in tot.items()})
# experts nibble entropy
for l in (0,10,19):
    for nm in ("w13_weight","w2_weight"):
        k=f"model.llm.layers.{l}.mlp.experts.{nm}"; 
        kk=[q for q in h if q.endswith(f"layers.{l}.mlp.experts.{nm}")][0]
        a,b=h[kk]["data_offsets"]; f.seek(base+a); x=np.frombuffer(f.read(min(b-a,40_000_000)),np.uint8)
        c=np.bincount(x&15,minlength=16)+np.bincount(x>>4,minlength=16)
        print(l,nm,h[kk]["dtype"],"nibble entropy",round(H(c),3))
