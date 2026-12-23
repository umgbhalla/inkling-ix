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
    rng=np.random.default_rng(0)
    for L in (0,12,23):
        for n in ('wq_du','wk_dv','wv_dv','wo_ud'):
            base=f'model.llm.layers.{L}.attn.{n}.weight';k='base_model.model.'+base.replace('.weight','.lora_A.weight')
            W=load(*idx[base],base);A=load(p,h,o,k);D=2.0*(load(p,h,o,k.replace('lora_A','lora_B'))@A);E=(W+D).astype(np.float16).astype(np.float32)-W
            X=rng.standard_normal((W.shape[1],64)).astype(np.float32)
            # input inside the adapter's read space
            Y=A.T@rng.standard_normal((32,64)).astype(np.float32)
            f=lambda Z:np.linalg.norm((E-D)@Z)/np.linalg.norm(D@Z)
            R.append([(E*D).sum()/(D**2).sum(),np.linalg.norm(E-D)/np.linalg.norm(D),f(X),f(Y)])
    print(ad,'median F16 merge [proj, err/delta Frobenius, err random input, err input in A row space]',np.median(np.array(R),0).round(4))
