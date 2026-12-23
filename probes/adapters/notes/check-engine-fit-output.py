
import json,struct,sys,numpy as np
root='/path/to/adapters/hf/'
bp='/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
def op(p):
    f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];return f,json.loads(f.read(n)),8+n
def raw(s,k):
    f,h,o=s;t=h[k];a,b=t['data_offsets'];f.seek(o+a);return f.read(b-a),t
def f32(s,k):
    d,t=raw(s,k)
    if t['dtype']=='F32':return np.frombuffer(d,'<f4').reshape(t['shape'])
    assert t['dtype']=='BF16',t; z=np.zeros((len(d)//2,2),'<u2');z[:,1]=np.frombuffer(d,'<u2');return z.view('<f4').reshape(t['shape'])
def rb(x): # nearest even bf16 by neighbours in float64
    x=np.asarray(x,np.float32);u=x.view(np.uint32);lo=u&np.uint32(0xffff0000);hi=lo+np.uint32(0x10000)
    L=lo.view(np.float32);H=hi.view(np.float32);x6=x.astype(np.float64)
    dl=np.abs(x6-L);dh=np.abs(H.astype(np.float64)-x6);odd=((lo>>np.uint32(16))&np.uint32(1)).astype(bool)
    return np.where((dh<dl)|((dh==dl)&odd),H,L)
b=op(bp);rng=np.random.default_rng(7)
# output level: x gaussian (bf16), or x made of 20% extra energy inside span(A). errors / |D x|
for a in ['opencode','pi','codex']:
    s=op(root+a+'/adapter_model.safetensors')
    for m in ['wq_du','wk_dv','wv_dv','wo_ud']:
        z={k:np.zeros(6) for k in ('gauss','span')}
        for l in range(0,24,3):
            p=f'base_model.model.model.llm.layers.{l}.attn.{m}.lora_'
            A=f32(s,p+'A.weight').astype(np.float64);B=f32(s,p+'B.weight').astype(np.float64);Wf=f32(b,f'model.llm.layers.{l}.attn.{m}.weight');W=Wf.astype(np.float64)
            M=rb((W+2*(B@A)).astype(np.float32)).astype(np.float64)
            g=rng.standard_normal((A.shape[1],32));Q,_=np.linalg.qr(A.T)
            for k,X in (('gauss',g),('span',Q@rng.standard_normal((32,32)))):
                X=rb(X.astype(np.float32)).astype(np.float64);d=2*(B@(A@X));w=W@X;t=w+d
                n=lambda v:(v**2).sum()
                base=rb(w.astype(np.float32));run=rb(t.astype(np.float32));mr=rb((M@X).astype(np.float32))
                z[k]+=[n(d),n(run-t),n(mr-t),n(w),(run!=base).mean(),n(M@X-t)]
        for k,v in z.items(): print(a,m,k,'|Dx|/|Wx| %.3f%% | output rounding alone %.0f%% | merged: weights only %.0f%%, incl rounding %.0f%% | outputs changed at runtime %.0f%%'%(100*(v[0]/v[3])**.5,100*(v[1]/v[0])**.5,100*(v[5]/v[0])**.5,100*(v[2]/v[0])**.5,100*v[4]/8),flush=True)
