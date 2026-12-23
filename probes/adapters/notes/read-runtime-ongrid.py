import json,struct,sys,glob,os
import numpy as np
H='/path/to/adapters/hf/';M='/path/to/models/Inkling-2-Mini-Instruct'
def hdr(p):
    f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];return json.loads(f.read(n)),8+n
def load(p,h,o,k):
    t=h[k];a,b=t['data_offsets'];f=open(p,'rb');f.seek(o+a);raw=f.read(b-a)
    d=t['dtype']
    if d=='BF16': x=(np.frombuffer(raw,'<u2').astype(np.uint32)<<16).view(np.float32)
    elif d=='F16': x=np.frombuffer(raw,'<f2').astype(np.float32)
    else: x=np.frombuffer(raw,'<f4')
    return x.reshape(t['shape'])
def bf16(x):
    u=x.astype(np.float32).view(np.uint32);r=((u>>16)&1);u2=(u+0x7fff+r)&0xffff0000
    return u2.astype(np.uint32).view(np.float32)
def aff(x,b,g=64):
    s=x.reshape(-1,g);lo=s.min(1,keepdims=True);hi=s.max(1,keepdims=True);st=np.maximum((hi-lo)/(2**b-1),1e-12)
    return (np.round((s-lo)/st)*st+lo).reshape(x.shape),st
idx={}
for p in sorted(glob.glob(M+'/*.safetensors')):
    h,o=hdr(p)
    for k in h:
        if k!='__metadata__': idx[k]=(p,h,o)

for ad in ['opencode','pi']:
    p=H+ad+'/adapter_model.safetensors';h,o=hdr(p);R=[]
    for L in (0,12,23):
        for n in ('wq_du','wk_dv','wv_dv','wo_ud'):
            base=f'model.llm.layers.{L}.attn.{n}.weight';k='base_model.model.'+base.replace('.weight','.lora_A.weight')
            W=load(*idx[base],base);D=2.0*(load(p,h,o,k.replace('lora_A','lora_B'))@load(p,h,o,k));r=[]
            for b in (4,8):
                q0,_=aff(W,b)
                s=q0.reshape(-1,64);q1,_=aff(q0+D,b);dq=q1-q0;r+=[float((dq*D).sum()/(D**2).sum())]
                # same frozen grid, nearest rounding
                w0=W.reshape(-1,64);lo=w0.min(1,keepdims=True);st=np.maximum((w0.max(1,keepdims=True)-lo)/(2**b-1),1e-12)
                q2=(np.clip(np.round(((q0+D).reshape(-1,64)-lo)/st),0,2**b-1)*st+lo).reshape(W.shape);d2=q2-q0
                r+=[float((np.abs(d2)>st.min()*.5).mean()),float((d2*D).sum()/(D**2).sum())]
            R.append(r)
    print(ad,'median [4bit rederived proj, 4bit frozen frac-changed, 4bit frozen proj, 8bit same x3]',np.median(np.array(R),0).round(5))
