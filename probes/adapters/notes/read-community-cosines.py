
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
hf='https://huggingface.co/'
L={}
for n in ['opencode','pi','hermes','codex','omp','dsh']: L[n]=lora(F(H+n+'/adapter_model.safetensors'),2.)
for n,s in [('spheron',2.),('forge',2.),('penance',2.),('atomic',2.),('onepass',2.),('swift',1.),('ptshalo',1.),('eager',1.)]: L[n]=lora(F(D+n+'.safetensors'),s)
L['eager_peft']=lora(F(D+'eager_peft.safetensors'),2.)
for n in ['prime_attn','compact_attn','nakrani_attn']: L[n]=lora(F(D+n+'.safetensors'),1.)
b=F(BASE); W={}
for k in b.h:
    m=re.fullmatch(r'model\.llm\.layers\.(\d+)\.attn\.(wq_du|wk_dv|wv_dv|wo_ud)\.weight',k)
    if m: W[(int(m.group(1)),m.group(2)[1])]=b.get(k)
print('base tensors',len(W),flush=True)
dot=lambda x,y,ks:float(sum(np.sum((x[k][0].T@y[k][0])*(x[k][1]@y[k][1].T)) for k in ks if k in x and k in y))
qk=[k for k in W]
wn=sum(float(np.sum(w.astype(np.float64)**2)) for w in W.values())
N={n:dot(l,l,qk)**.5 for n,l in L.items()}
for n,l in L.items():
    allk=set(l); tot=dot(l,l,allk); bym={m:round(dot(l,l,[k for k in allk if k[1]==m])/tot,3) for m in 'qkvorgs'}
    core=dot(l,l,[k for k in qk if 6<=k[0]<18])/N[n]**2
    print(f'{n:16s} relnorm%={100*N[n]/wn**.5:.3f} core6-17={core:.2f} energy {bym}',flush=True)
names=list(L)
print('COS qkvo',flush=True)
print(' '*16,' '.join(n[:8].rjust(8) for n in names),flush=True)
for n in names: print(n.ljust(16),' '.join(f'{dot(L[n],L[m],qk)/N[n]/N[m]:8.3f}' for m in names),flush=True)
# dense edits
def dense(name,T):
    dn=sum(float(np.sum(d**2)) for d in T.values()); ks=list(T)
    print(name,'tensors',len(T),'relnorm of touched %',100*(dn/sum(float(np.sum(W[k].astype(np.float64)**2)) for k in ks))**.5,flush=True)
    for k in ks[:12]:
        s=np.linalg.svd(T[k]@T[k].T if T[k].shape[0]<=T[k].shape[1] else T[k].T@T[k],compute_uv=False)
        print('  ',k,'rel%.3f%%'%(100*np.linalg.norm(T[k])/np.linalg.norm(W[k])),'energy r1 %.2f r4 %.2f r32 %.2f'%(s[0]/s.sum(),s[:4].sum()/s.sum(),s[:32].sum()/s.sum()),flush=True)
    for n,l in L.items():
        ip=sum(float(np.sum((l[k][0].T@T[k])*l[k][1])) for k in ks); print('   cos',n,round(ip/dn**.5/dot(l,l,ks)**.5,3),flush=True)
c=F(D+'concise.safetensors'); T={}
for k in c.h: T[key(k)]=c.get(k)-W[key(k)]
dense('concise',T)
cv=F(D+'caveling.safetensors'); T={}
for i in (5,12,23):
    for t in ('wq_du','wk_dv','wv_dv','wo_ud'): T[(i,t[1])]=cv.get(f'model.llm.layers.{i}.attn.{t}.weight')-W[(i,t[1])]
dense('caveling(layers 5,12,23)',T)
