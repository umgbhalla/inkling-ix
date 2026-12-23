# Runtime LoRA vs merging into the BF16 weights. CPU only, reads safetensors only.
import json,struct,sys,time,ctypes as c,os
import numpy as np
root='/path/to/adapters/hf/'
base='/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
lib=c.CDLL(sys.argv[1]).pack_lossless
lib.argtypes=[c.c_void_p,c.c_uint,c.c_uint,c.c_void_p,c.c_void_p]
class ST:
    def __init__(s,p):
        s.f=open(p,'rb'); n=struct.unpack('<Q',s.f.read(8))[0]; s.h=json.loads(s.f.read(n)); s.o=8+n
    def get(s,k,raw=False):
        t=s.h[k]; a,b=t['data_offsets']; s.f.seek(s.o+a); d=s.f.read(b-a)
        if t['dtype']=='BF16':
            u=np.frombuffer(d,np.uint16).reshape(t['shape']); return u if raw else wid(u)
        assert t['dtype']=='F32'; return np.frombuffer(d,np.float32).reshape(t['shape'])
def wid(u): return (u.astype(np.uint32)<<16).view(np.float32)
def bfb(x):
    u=x.astype(np.float32).view(np.uint32); return ((u+np.uint32(0x7fff)+((u>>np.uint32(16))&np.uint32(1)))>>np.uint32(16)).astype(np.uint16)
def packed(u):
    u=np.ascontiguousarray(u); r,k=u.shape; st=np.empty(u.nbytes,np.uint8); m=np.empty(r*8,np.uint8)
    return lib(u.ctypes.data,r,k,st.ctypes.data,m.ctypes.data)
B=ST(base); mods=['wq_du','wk_dv','wv_dv','wo_ud']; res={}
t0=time.time()
for a in sys.argv[2].split(','):
    L=ST(root+a+'/adapter_model.safetensors'); agg={}
    exact=tot=0; f16=0.0
    for l in range(24):
        for m in mods:
            p='base_model.model.model.llm.layers.%d.attn.%s.lora_'%(l,m)
            A=L.get(p+'A.weight'); Bm=L.get(p+'B.weight')
            for x in (A,Bm):
                exact+=int((wid(bfb(x))==x).sum()); tot+=x.size
            Wu=B.get('model.llm.layers.%d.attn.%s.weight'%(l,m),True); W=wid(Wu)
            D=2.0*(Bm@A)
            Dq=2.0*(wid(bfb(Bm))@wid(bfb(A)))
            Mu=bfb(W+D); E=wid(Mu)-W
            g=agg.setdefault(m,[0.0]*8)
            g[0]+=float((D.astype(np.float64)**2).sum()); g[1]+=float((W.astype(np.float64)**2).sum())
            g[2]+=float(((E-D).astype(np.float64)**2).sum()); g[3]+=int((Mu!=Wu).sum()); g[4]+=W.size
            g[5]+=float(((Dq-D).astype(np.float64)**2).sum())
            if a==sys.argv[3]:
                g[6]+=packed(Wu); g[7]+=packed(Mu)
    print(a,'values already exact in BF16: %d of %d'%(exact,tot))
    for m,g in agg.items():
        print('  %s |sBA|/|W| %.5f | merged-BF16 delta error %.4f | entries changed %.4f | BF16 A,B delta error %.5f | packed rows base %d merged %d'%(m,(g[0]/g[1])**.5,(g[2]/g[0])**.5,g[3]/g[4],(g[5]/g[0])**.5,g[6],g[7]))
    print('  sec %.0f'%(time.time()-t0),flush=True)
