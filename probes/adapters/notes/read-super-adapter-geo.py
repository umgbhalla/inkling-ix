
import sys,re,json
import numpy as np
from safetensors import safe_open
import torch
torch.set_num_threads(2)
def load(p):
    f=safe_open(p,'pt');d={}
    for k in f.keys():
        m=re.search(r'layers\.(\d+)\..*?\.([a-z_]+)\.lora_([AB])',k)
        d[(int(m[1]),m[2],m[3])]=f.get_tensor(k).double()
    return d
hf,prag=sys.argv[1:3]
N=['pi','hermes','codex','opencode','omp','dsh']
P={n:load(f'{hf}/{n}/adapter_model.safetensors') for n in N}
print(len(P['pi']),list(P['pi'])[:4])
M={r:load(f'{prag}/r{r}.safetensors') for r in (160,32)}
print({k:tuple(v.shape) for k,v in list(M[160].items())[:4]})
keys=sorted({k[:2] for k in P['pi']}); print(len(keys), keys==sorted({k[:2] for k in M[160]}))
s=2.0
def ip(a,b,k): # <BaAa,BbAb>
    return s*s*((a[k+('B',)].T@b[k+('B',)])*(a[k+('A',)]@b[k+('A',)].T)).sum().item()
def tot(a,b): return sum(ip(a,b,k) for k in keys)
G=np.array([[tot(P[a],P[b]) for b in N] for a in N]); nn=np.sqrt(np.diag(G))
print('norms',dict(zip(N,nn.round(4)))); print('global cos\n',(G/np.outer(nn,nn)).round(3))
pl=[ip(P[a],P[b],k)/np.sqrt(ip(P[a],P[a],k)*ip(P[b],P[b],k)) for i,a in enumerate(N[:5]) for b in N[i+1:5] for k in keys]
print('per-matrix cos of five: mean',np.mean(pl),'min',min(pl),'max',max(pl))
g=G[:5,:5]
for r,m in M.items():
    c=np.array([tot(m,P[a]) for a in N]);n2=tot(m,m)
    w=np.linalg.solve(g,c[:5]); ex=(w@g@w)/n2
    print('merged rank',r,'norm',n2**.5,'cos to parents',dict(zip(N,(c/nn/n2**.5).round(3))),'LSQ weight per parent',w.round(3),'share of energy explained by weighted sum',round(ex,4))
    print('  retained along each parent (proj coeff)',dict(zip(N,(c/nn**2).round(3))))
for w in (.2,.5,1): v=np.full(5,w); print('plain sum weight',w,'norm',(v@g@v)**.5,'proj coeff',((g@v)/np.diag(g)).round(3))
v=np.full(5,.2);c=tot(M[160],M[32]);print('cos r160-r32',c/(tot(M[160],M[160])*tot(M[32],M[32]))**.5)
