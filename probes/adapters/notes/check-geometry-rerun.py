# independent check: torch, explicit products, no shared code with exp-geometry.py
import torch, json, sys, itertools, re, time
from safetensors import safe_open
torch.set_num_threads(2); torch.manual_seed(1)
HF,BASE=sys.argv[1:3]; HV=set(map(int,sys.argv[3].split(','))); N=['pi','opencode','hermes','codex','omp','dsh']
W=safe_open(BASE,'pt'); S={n:safe_open(f'{HF}/{n}/adapter_model.safetensors','pt') for n in N}
bk=list(W.keys()); at=[k for k in bk if '.attn.w' in k]
print('attn.w tensors',len(at),{W.get_slice(k).get_dtype() for k in at},'attn quant-ish',[k for k in bk if '.attn.' in k and 'layers.0.' in k])
ks=sorted(S['pi'].keys()); print(len(ks),all(sorted(S[n].keys())==ks for n in N),{re.sub(r'\d+','N',k) for k in ks},{S[n].get_slice(k).get_dtype() for n in N for k in ks})
prs=list(itertools.combinations(range(6),2)); G=torch.zeros(24,4,6,6,dtype=torch.float64); bw=torch.zeros(24,4,dtype=torch.float64)
AG=torch.zeros(6,6,dtype=torch.float64); r32=[];loo=[];kept=[];oo=[];io=[];mg=[];pr=[];ini=[];xl=[];null=[]
t0=time.time(); prevB={}; sys.stdout.reconfigure(line_buffering=True)
for l in range(24):
  for mi,m in enumerate(['wq_du','wk_dv','wv_dv','wo_ud']):
    w=W.get_tensor(f'model.llm.layers.{l}.attn.{m}.weight').float(); bw[l,mi]=(w.double()**2).sum()
    A=[];B=[]
    for n in N:
      q=f'base_model.model.model.llm.layers.{l}.attn.{m}.lora_'; A.append(S[n].get_tensor(q+'A.weight').double()); B.append(S[n].get_tensor(q+'B.weight').double())
    if l==0: print(m,tuple(w.shape),tuple(A[0].shape),tuple(B[0].shape))
    assert w.shape==(B[0].shape[0],A[0].shape[1])
    for i in range(6):
      for j in range(6):
        G[l,mi,i,j]=4*((B[i].T@B[j])*(A[i]@A[j].T)).sum(); AG[i,j]+=(A[i]*A[j]).sum()
    n_=A[0].shape[1]; a=A[0]; ini.append([float(a.std()*(3*n_)**.5),float(a.abs().max()*n_**.5),float((a**4).mean()/(a**2).mean()**2)])
    f=G[l,mi].diag().sqrt()
    if m in prevB: # different-layer pairing keeps real B structure
      pB,pf=prevB[m]
      for i,j in prs: xl.append(float(4*((B[i].T@pB[j])*(A[i]@A[j].T)).sum()/f[i]/pf[j]))
    prevB[m]=(B,f)
    if l not in HV: continue
    # reduced coordinates in stacked A row space
    Qa=torch.linalg.qr(torch.cat(A).T)[0]; D=[2*B[i]@(A[i]@Qa) for i in range(6)]
    e=torch.linalg.eigvalsh(sum(D).T@sum(D)).flip(0); r32.append(float(e[:32].sum()/e.sum()))
    qm=torch.linalg.qr((sum(A)/6).T)[0]; U=[torch.linalg.qr(b)[0] for b in B]; V=[torch.linalg.qr(a.T)[0] for a in A]
    for i in range(6):
      kept.append(float((2*B[i]@(A[i]@qm)).norm()**2/f[i]**2))
      s=torch.linalg.eigvalsh(D[i].T@D[i]); pr.append(float(s.sum()**2/(s**2).sum()))
      C=torch.cat([D[j]/f[j] for j in range(6) if j!=i],1); ev,vv=torch.linalg.eigh(C.T@C); u=(C@vv[:,-32:])/ev[-32:].sqrt()
      loo.append(float((u.T@D[i]).norm()**2/f[i]**2))
    for i,j in prs: oo.append(float((U[i].T@U[j]).norm()**2/32)); io.append(float((V[i].T@V[j]).norm()**2/32))
    for i in range(6):
      d=(2*B[i]@A[i]).float(); E=(w+d).bfloat16().float()-w; er=(E-d); v=V[i].float()
      mg.append([float((E!=0).float().mean()),float((E.double()*d).sum()/f[i]**2),float(er.norm()/f[i]),float((er@v).norm()/f[i]),float(((E@v)*(d@v)).sum()/f[i]**2)])
def cm(g): d=g.diag().sqrt(); return g/d[:,None]/d[None]
off=~torch.eye(6,dtype=bool)
def mc(g): c=cm(g)[off]; return [round(float(x),4) for x in (c.mean(),c.min(),c.max())]
print('rawA',cm(AG)[off].min().item(),cm(AG)[off].max().item()); mean=lambda x: torch.tensor(x).double().mean(0).tolist()
print('all',mc(G.sum((0,1)))); core=torch.zeros(24,dtype=bool); core[6:18]=1
for nm,z in dict(looped=core,other=~core).items(): print(nm,mc(G[z].sum((0,1))))
for a,b in [(0,6),(0,11),(11,24),(11,18),(18,24),(18,19)]: print('layers',a,b-1,mc(G[a:b].sum((0,1))))
c=cm(G.sum((0,1))); L,Qe=torch.linalg.eigh(c); print('eig',L.tolist(),'top pca share',float(L[-1]/6)); 
print('rel pct',(100*(G.sum((0,1)).diag()/bw.sum())**.5).tolist())
# leave-one-layer-block / sign flip by module
sg=(torch.randint(0,2,(2000,24,4)).double()*2-1); fl=[]; f=G.sum((0,1)).diag().sqrt()
nG=G/f[:,None]/f[None]; H=nG[...,off].mean(-1); fl=(sg*H).sum((1,2)); print('signflip sd per module',float(fl.std()),'obs',float(H.sum()),'by layer',float((sg[:,:,0]*H.sum(1)).sum(1).std()))
x=torch.tensor(xl); print('cross-layer cos mean/sd',float(x.mean()),float(x.std()))
print('neg layer means',[round(float(cm(G[l].sum(0))[off].mean()),4) for l in range(24)])
print('sum r32',mean(r32),min(r32),'commonA kept',mean(kept),min(kept),'loo32',mean(loo),'out',mean(oo),'in',mean(io),'effrank',mean(pr))
print('merge changed,kept,err, err on adapter inputs, kept on adapter inputs',mean(mg)); print('init std ratio, max*sqrt n, kurt',mean(ini),torch.tensor(ini).amin(0).tolist(),torch.tensor(ini).amax(0).tolist())
print('equal-weight sum share: |sum|2 / trace',float(G.sum()/G.sum((0,1)).trace()), 'sec',time.time()-t0)
