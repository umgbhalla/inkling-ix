import sys,re
import numpy as np
from safetensors import safe_open
root=sys.argv[1];names=['pi','opencode','hermes','codex','omp','dsh']
D={}
for n in names:
    d={}
    with safe_open(f'{root}/{n}/adapter_model.safetensors','np') as f:
        for k in f.keys():
            m=re.match(r'(.*)\.lora_([AB])(?:\.default)?\.weight$',k);d.setdefault(m.group(1),{})[m.group(2)]=f.get_tensor(k).astype(np.float64)
    D[n]=d
mods=sorted(D['pi'])
cosA=[];relA=[];relerr={(s,r):[] for s in ('6','3') for r in (8,16,32,64)};err_tot={};lin=[];pr=[];ret=np.zeros(6);nn=np.zeros(6)
sets={'6':names,'3':['pi','opencode','hermes']}
Astd=[]
for m in mods:
    A=[D[n][m]['A'] for n in names]
    Astd.append((A[0].std(),abs(A[0]).max()))
    for i in range(6):
        for j in range(i):
            cosA.append(np.sum(A[i]*A[j])/np.linalg.norm(A[i])/np.linalg.norm(A[j]));relA.append(np.linalg.norm(A[i]-A[j])/np.linalg.norm(A[i]))
    for s,ns in sets.items():
        Bc=np.concatenate([D[n][m]['B'] for n in ns],1);Ac=np.concatenate([D[n][m]['A'] for n in ns],0)
        qb,rb=np.linalg.qr(Bc);qa,ra=np.linalg.qr(Ac.T)
        sv=np.linalg.svd(rb@ra.T,compute_uv=False);t=(sv**2).sum()
        for r in (8,16,32,64):
            e=(sv[r:]**2).sum();relerr[(s,r)].append(np.sqrt(e/t));a=err_tot.setdefault((s,r),[0,0]);a[0]+=e;a[1]+=t
        if s=='6':
            # factor-averaged A, summed B vs exact sum
            Am=sum(D[n][m]['A'] for n in ns)/6;Bs=sum(D[n][m]['B'] for n in ns)
            X=np.concatenate([Bc,-Bs],1);Y=np.concatenate([Ac,Am],0)
            q1,r1=np.linalg.qr(X);q2,r2=np.linalg.qr(Y.T);lin.append((np.sum((r1@r2.T)**2),t))
    for i,n in enumerate(names):
        g=sum(np.sum((D[n][m]['B'].T@D[k][m]['B'])*(D[n][m]['A']@D[k][m]['A'].T)) for k in names)
        s2=np.sum((D[n][m]['B'].T@D[n][m]['B'])*(D[n][m]['A']@D[n][m]['A'].T));ret[i]+=g;nn[i]+=s2
print('n modules',len(mods),'A std/max',Astd[0],'kaiming-uniform bound 1/sqrt(d)',1/np.sqrt(D['pi'][mods[0]]['A'].shape[1]))
print('cos(A_i,A_j) min/mean',min(cosA),np.mean(cosA),'rel diff A mean/max',np.mean(relA),max(relA))
for k,v in err_tot.items(): print('merge of',k[0],'rank',k[1],'rel Frobenius error overall',np.sqrt(v[0]/v[1]).round(5),'worst module',max(relerr[k]).round(5))
print('sumB*meanA rel err',np.sqrt(sum(a for a,_ in lin)/sum(b for _,b in lin)))
print('projection of plain sum on each adapter',dict(zip(names,(ret/nn).round(3))))
