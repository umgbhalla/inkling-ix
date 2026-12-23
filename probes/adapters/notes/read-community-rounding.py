
import sys,json,struct,re,urllib.request,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
D='/path/to/adapters/out/read-community-files/'
H='/path/to/adapters/hf/'
BASE='/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
def conv(raw,dt,sh):
    if dt=='BF16': a=(np.frombuffer(raw,'<u2').astype(np.uint32)<<16).view(np.float32)
    elif dt=='F32': a=np.frombuffer(raw,'<f4')
    elif dt=='F16': a=np.frombuffer(raw,'<f2').astype(np.float32)
    else: raise Exception(dt)
    return a.reshape(sh)
class F:
    def __init__(s,p):
        s.p=p; f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; s.h=json.loads(f.read(n)); s.h.pop('__metadata__',None); s.o=8+n; s.f=f
    def get(s,k):
        v=s.h[k]; a,b=v['data_offsets']; s.f.seek(s.o+a); return conv(s.f.read(b-a),v['dtype'],v['shape'])
class R:
    def __init__(s,u):
        s.u=u; n=struct.unpack('<Q',s.r(0,7))[0]; s.h=json.loads(s.r(8,7+n)); s.h.pop('__metadata__',None); s.o=8+n
    def r(s,a,b):
        for i in range(4):
            try: return urllib.request.urlopen(urllib.request.Request(s.u,headers={'Range':f'bytes={a}-{b}'}),timeout=60).read()
            except Exception as e: err=e; time.sleep(1+i)
        raise err
    def get(s,k):
        v=s.h[k]; a,b=v['data_offsets']; return conv(s.r(s.o+a,s.o+b-1),v['dtype'],v['shape'])
def key(k):
    m=re.search(r'layers\.(\d+)\.',k)
    if not m or 'experts' in k: return None
    for a,b in [('wq_du','q'),('q_proj','q'),('wk_dv','k'),('k_proj','k'),('wv_dv','v'),('v_proj','v'),('wo_ud','o'),('o_proj','o'),('wr_du','r'),('relative_position','r'),('gate_attn','g'),('sink','s')]:
        if a in k:
            if 'sconv' in k: return None
            if 'o_proj.gate' in k: b='g'
            return (int(m.group(1)),b)
def lora(f,scale):
    A={};B={}
    ks=[k for k in f.h if key(k)]
    with ThreadPoolExecutor(6) as ex: vals=list(ex.map(f.get,ks)) if isinstance(f,R) else [f.get(k) for k in ks]
    for k,v in zip(ks,vals): (A if 'lora_A' in k else B)[key(k)]=v
    return {k:(B[k]*scale,A[k]) for k in A}

def bf(x):
    u=x.astype(np.float32).view(np.uint32).astype(np.uint64); r=((u+0x7fff+((u>>16)&1))>>16).astype(np.uint32); return (r<<16).view(np.float32)
b=F(BASE); M={'q':'wq_du','k':'wk_dv','v':'wv_dv','o':'wo_ud'}
Ls={'opencode':lora(F(H+'opencode/adapter_model.safetensors'),2.),'swift':lora(F(D+'swift.safetensors'),1.),'ptshalo':lora(F(D+'ptshalo.safetensors'),1.)}
for n,l in Ls.items():
    dd=ee=pp=0;ch=[]
    for i in range(0,24,3):
        for m,t in M.items():
            W=b.get(f'model.llm.layers.{i}.attn.{t}.weight'); d=l[(i,m)][0]@l[(i,m)][1]; a=bf(W+d)-W
            dd+=float((d*d).sum()); ee+=float(((a-d)**2).sum()); pp+=float((a*d).sum()); ch.append(float((a!=0).mean()))
    print(n,'noise/delta norm %.2f'%((ee/dd)**.5),'projection kept %.2f'%(pp/dd),'entries changed %.2f'%np.mean(ch),flush=True)
