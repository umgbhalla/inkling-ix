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
ks=[k for k in idx if '.layers.0.' in k]
for k in ks: print(k,idx[k][1][k]['dtype'],idx[k][1][k]['shape'])
for ad in (sys.argv[1:] or ['opencode','pi']):
    p=H+ad+'/adapter_model.safetensors';h,o=hdr(p);As=[k for k in h if 'lora_A' in k]
    print(ad,len(As),As[0],h[As[0]])
    tot=sum(np.prod(h[k]['shape']) for k in h if k!='__metadata__');print('params',tot)
    vis=0
    for k in h:
        if k=='__metadata__':continue
        L=int(k.split('.layers.')[1].split('.')[0]);vis+=np.prod(h[k]['shape'])*(3 if 6<=L<=17 else 1)
    print('LoRA MACs per token',vis)
    R=[]
    for k in As:
        L=int(k.split('.layers.')[1].split('.')[0])
        if L not in(0,6,12,17,23):continue
        base=k.split('base_model.model.')[-1].replace('.lora_A.weight','.weight')
        if base not in idx: print('missing',base);continue
        W=load(*idx[base],base);A=load(p,h,o,k);B=load(p,h,o,k.replace('lora_A','lora_B'))
        D=2.0*(B@A);T=W+D;e=bf16(T)-T;r=[base.split('model.llm.')[-1],np.linalg.norm(D)/np.linalg.norm(W),np.linalg.norm(e)/np.linalg.norm(D),float((bf16(T)==W).mean())]
        for b in (4,8):
            q0,st=aff(W,b);q1,_=aff(T,b);dq=q1-q0
            q2=T-0;same=float((q1==q0).mean())
            r+=[np.linalg.norm((q1-T))/np.linalg.norm(D),float(np.sqrt((D**2).mean())/np.median(st)),float((dq*D).sum()/(D**2).sum())]
        R.append(r);print(' '.join(x if isinstance(x,str) else '%.4g'%x for x in r))
    print('median',np.median(np.array([x[1:] for x in R]),0))
