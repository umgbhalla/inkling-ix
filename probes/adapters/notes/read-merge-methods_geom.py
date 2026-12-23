import sys,json,re,os
import numpy as np
from safetensors import safe_open
root=sys.argv[1];names=['pi','opencode','hermes','codex','omp','dsh']
D={};shapes={}
for n in names:
    d={}
    with safe_open(f'{root}/{n}/adapter_model.safetensors','np') as f:
        for k in f.keys():
            t=f.get_tensor(k).astype(np.float32)
            m=re.match(r'(.*)\.lora_([AB])(?:\.default)?\.weight$',k)
            d.setdefault(m.group(1),{})[m.group(2)]=t
    D[n]=d
mods=sorted(D['pi']);print(len(mods),mods[:2])
for n in names: assert sorted(D[n])==mods,n
kind=lambda m:m.split('.')[-1]
kinds=sorted({kind(m) for m in mods})
for k in kinds:
    m=[x for x in mods if kind(x)==k][0];print(k,'A',D['pi'][m]['A'].shape,'B',D['pi'][m]['B'].shape)
N=len(names)
G={k:np.zeros((N,N)) for k in kinds};OA={k:[] for k in kinds};OB={k:[] for k in kinds}
for m in mods:
    QA=[np.linalg.qr(D[n][m]['A'].T)[0] for n in names];QB=[np.linalg.qr(D[n][m]['B'])[0] for n in names]
    for i in range(N):
        for j in range(i,N):
            a=D[names[i]][m];b=D[names[j]][m]
            v=float(np.sum((a['B'].T@b['B'])*(a['A']@b['A'].T)))*4
            G[kind(m)][i,j]+=v
            if i!=j:
                G[kind(m)][j,i]+=v
                r=a['A'].shape[0]
                OA[kind(m)].append(np.sum((QA[i].T@QA[j])**2)/r);OB[kind(m)].append(np.sum((QB[i].T@QB[j])**2)/r)
tot=sum(G.values());s=np.sqrt(np.diag(tot))
np.set_printoptions(precision=3,suppress=True)
print('norms',dict(zip(names,s.round(3))));print('cos all\n',tot/np.outer(s,s))
for k in kinds:
    q=np.sqrt(np.diag(G[k]));c=G[k]/np.outer(q,q);iu=np.triu_indices(N,1)
    sh=[D['pi'][x] for x in mods if kind(x)==k][0]
    print(k,'norm',q.round(3),'cos min/mean/max',c[iu].min().round(4),c[iu].mean().round(4),c[iu].max().round(4),'ovA',np.mean(OA[k]).round(4),'floor',round(sh['A'].shape[0]/sh['A'].shape[1],4),'ovB',np.mean(OB[k]).round(4),'floor',round(sh['B'].shape[1]/sh['B'].shape[0],4))
for w in ('sum','half','1/6'):
    f={'sum':1,'half':.5,'1/6':1/6}[w]
    print('merged norm',w,f*np.sqrt(tot.sum()),'mean single',s.mean())
i=[names.index(x) for x in ('pi','opencode','hermes')];print('3-way half',.5*np.sqrt(tot[np.ix_(i,i)].sum()))
