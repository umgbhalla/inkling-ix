
import json,struct,urllib.request,numpy as np
D={'F32':np.float32,'F16':np.float16}
def rng(u,a,b): return urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={a}-{b}'})).read()
def hdr(r):
    u=f'https://huggingface.co/harness-hub/{r}/resolve/main/adapter_model.safetensors'
    n=struct.unpack('<Q',rng(u,0,7))[0];return u,n+8,json.loads(rng(u,8,7+n))
def get(H,k):
    u,o,h=H;t=h[k];a,b=t['data_offsets'];raw=rng(u,o+a,o+b-1)
    if t['dtype']=='BF16': x=np.frombuffer(np.left_shift(np.frombuffer(raw,np.uint16).astype(np.uint32),16).tobytes(),np.float32)
    else: x=np.frombuffer(raw,D[t['dtype']])
    return x.reshape(t['shape']).astype(np.float64)
S=hdr('Qwen3.8-27B-super-adapter');P=[hdr(f'Qwen3.8-27B-{n}-adapted') for n in('pi','hermes','opencode')]
ks=[k for k in S[2] if k!='__metadata__'];print(len(ks),ks[0],S[2][ks[0]]['dtype'],[len(p[2]) for p in P])
for kA in [k for k in ks if 'lora_A' in k][::97][:4]:
    kB=kA.replace('lora_A','lora_B');A=get(S,kA);B=get(S,kB)
    pa=[get(p,kA) for p in P];pb=[get(p,kB) for p in P]
    I=np.vstack(pa);
    def fro(b1,a1,b2,a2): return ((b1.T@b2)*(a1@a2.T)).sum()
    T=np.hstack([.5*b for b in pb]);C=np.vstack(pa)
    e=fro(B,A,B,A)-2*fro(B,A,T,C)+fro(T,C,T,C)
    n=[fro(b,a,b,a)**.5 for a,b in zip(pa,pb)]
    print(kA,A.shape,B.shape,'rel err',(max(e,0)/fro(T,C,T,C))**.5,'cos',[round(fro(pb[i],pa[i],pb[j],pa[j])/n[i]/n[j],4) for i,j in((0,1),(0,2),(1,2))])
