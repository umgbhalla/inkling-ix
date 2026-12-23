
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
import ctypes as c
b=op(bp);lib=c.CDLL(sys.argv[1]).pack_lossless;lib.argtypes=[c.c_void_p,c.c_uint,c.c_uint,c.c_void_p,c.c_void_p]
s=op(root+'opencode/adapter_model.safetensors')
def pk(x):
    u=np.ascontiguousarray((x.view(np.uint32)>>16).astype(np.uint16));st=np.empty(u.nbytes,np.uint8);m=np.empty(u.shape[0]*8,np.uint8)
    return lib(u.ctypes.data,*u.shape,st.ctypes.data,m.ctypes.data)
for m in ['wq_du','wk_dv','wv_dv','wo_ud']:
    r=[0,0,0]
    for l in range(24):
        p=f'base_model.model.model.llm.layers.{l}.attn.{m}.lora_';W=f32(b,f'model.llm.layers.{l}.attn.{m}.weight')
        M=rb(W+2*(f32(s,p+'B.weight')@f32(s,p+'A.weight')).astype(np.float32));r[0]+=pk(W);r[1]+=pk(np.ascontiguousarray(M));r[2]+=W.shape[0]
    print(m,r,flush=True)
