
import numpy as np
Z=np.load(__import__('sys').argv[1]); tags=sorted({k.split('|')[0] for k in Z.keys()})
LD=np.concatenate([Z[t+'|LD'][...,1:] for t in tags],-1); N=LD.shape[-1]
POS=np.concatenate([np.arange(1,len(Z[t+'|cls'])) for t in tags]); TX=np.concatenate([[t]*(len(Z[t+'|cls'])-1) for t in tags])
F=LD.reshape(96,N).T; Fz=(F-F.mean(0))/(F.std(0)+1e-9); u,s,vt=np.linalg.svd(Fz,full_matrices=False); pc1=u[:,0]*s[0]; pc1*=np.sign(np.corrcoef(pc1,F.mean(1))[0,1])
sp=lambda a,b: np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
for t in tags:
  m=TX==t; print(t,'rho(PC1,pos) %.3f'%sp(pc1[m],POS[m]))
m=TX=='t1_prose64'; p=pc1[m]; print('t1 PC1 pos1-15 %.2f pos25-38 %.2f'%(p[0:15].mean(),p[24:38].mean()))
