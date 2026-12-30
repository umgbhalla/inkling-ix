# rank lens (H8): effective rank of loop states, shared subspaces, safe compression. CPU numpy only.
# usage: rank.py OUT.json tag1 tag2 ...   (traces in $RUNS/<tag>.npz; token 0 dropped as sink)
import numpy as np, json, struct, sys, os
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
RH='/Users/umang/models/Inkling-2-Mini-DFlash2-RedHat/model.safetensors'
out_path=sys.argv[1]; tags=sys.argv[2:]
def opener(path):
  f=open(path,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
  def W(k):
    m=H[k]; a,b=m['data_offsets']
    if m['dtype']=='F32': return np.array(np.memmap(path,np.float32,'r',base+a,(b-a)//4)).reshape(m['shape'])
    assert m['dtype']=='BF16',m['dtype']
    return np.memmap(path,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
  return W,H
bf2f=lambda u:(np.asarray(u).astype(np.uint32)<<16).view(np.float32)
Wt,_=opener(CK); Wr,Hr=opener(RH)
def load(tag):
  Z=np.load('%s/%s.npz'%(RUNS,tag)); g=lambda v,k: Z['%02d.%s'%(v,k)][1:].astype(np.float64)
  S={'x0':g(0,'partial_in'),'B1':g(5,'partial_out')}
  for p in range(3): S['B2^%d'%p]=g(11+12*p,'partial_out'); S['B3^%d'%p]=g(17+12*p,'partial_out')
  S['B4']=g(47,'partial_out'); S['y']=Z['y'][1:].astype(np.float64)
  S['f4']=g(4,'partial_out'); S['f22']=g(22,'partial_out'); S['f40']=g(40,'partial_out'); S['f46']=g(46,'partial_out')
  V={v:g(v,'partial_out') for v in range(48)}
  return S,V
def spec(X):
  Xc=X-X.mean(0); s2=np.linalg.svd(Xc,compute_uv=False)**2; e=s2/s2.sum(); c=np.cumsum(e)
  k=np.arange(1,len(s2)+1); m=(k>=2)&(k<=min(32,len(s2)//2))
  slope=np.polyfit(np.log(k[m]),np.log(s2[m]+1e-30),1)[0] if m.sum()>2 else float('nan')
  return dict(N=len(X),PR=float(s2.sum()**2/(s2**2).sum()),r90=int(np.searchsorted(c,0.9)+1),r99=int(np.searchsorted(c,0.99)+1),
    top1=float(e[0]),top5=float(c[min(4,len(c)-1)]),slope=float(slope),meanShare=float(1-(Xc**2).sum()/(X**2).sum()))
def basis(X,k):
  mu=X.mean(0); U=np.linalg.svd(X-mu,full_matrices=False)[2][:k]; return mu,U
def recon(X,mu,U): return mu+((X-mu)@U.T)@U
rms=lambda x: np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)
def attn_res(src,q):
  x=np.stack(src); r=1/rms(x); l=(x@(q/np.sqrt(q.size)))[...,None]*r; e=np.exp(l-l.max(0)); return (e*r*x).sum(0)/e.sum(0), (e/e.sum(0))[...,0]
D={t:load(t) for t in tags}; R={'tags':tags,'N':{t:len(D[t][0]['y']) for t in tags}}
SN=list(D[tags[0]][0]); multi=tags
# fc of RedHat: h = rmsnorm(fc(cat[x0,f40,B3^2,f46,y]))
FC=bf2f(Wr('fc.weight')).astype(np.float64); HN=bf2f(Wr('hidden_norm.weight')) if Hr['hidden_norm.weight']['dtype']=='BF16' else Wr('hidden_norm.weight')
RHP=['x0','f40','B3^2','f46','y']
def hfc(parts): z=np.concatenate(parts,-1)@FC.T; return z/rms(z)*HN
for t in tags: D[t][0]['h_rh']=hfc([D[t][0][k] for k in RHP])
SN=SN+['h_rh']
# 1. per-text and pooled spectra
R['spec']={s:{t:spec(D[t][0][s]) for t in tags} for s in SN}
for s in SN: R['spec'][s]['pooled']=spec(np.concatenate([D[t][0][s] for t in multi]))
R['visit']={v:{**{t:spec(D[t][1][v]) for t in multi},'pooled':spec(np.concatenate([D[t][1][v] for t in multi]))} for v in range(48)}
# 2. principal angles between per-text top-k subspaces (k=8,16): mean cos^2 (1=identical, k/2304 random)
R['angles']={}
for s in SN:
  R['angles'][s]={}
  for k in (4,8,16):
    Us={t:basis(D[t][0][s],k)[1] for t in multi}; vals=[]; c1=[]
    for i,a in enumerate(multi):
      for b in multi[i+1:]:
        c=np.linalg.svd(Us[a]@Us[b].T,compute_uv=False); vals.append(float((c**2).mean())); c1.append(float(c[0]))
    R['angles'][s][k]=dict(meanCos2=float(np.mean(vals)) if vals else None,minCos2=float(np.min(vals)) if vals else None,maxCos1=float(np.mean(c1)) if c1 else None)
# 3. leave-one-text-out compression: basis (mean + top-k) from the other texts; held-out energy captured (centred on held-out mean and absolute rel err)
KS=[4,8,16,32,64,128,256]
def others(t,s): return np.concatenate([D[u][0][s] for u in multi if u!=t])
R['loto']={}
for s in SN:
  R['loto'][s]={}
  for t in multi:
    O=others(t,s); X=D[t][0][s]; mu=O.mean(0); Vt=np.linalg.svd(O-mu,full_matrices=False)[2]; row={}
    Xc=X-X.mean(0)
    for k in KS:
      if k>len(Vt): continue
      U=Vt[:k]; Xh=recon(X,mu,U)
      row[k]=dict(capC=float(((Xc@U.T)**2).sum()/(Xc**2).sum()),relErr=float(np.median(np.linalg.norm(Xh-X,axis=1)/np.linalg.norm(X,axis=1))),
                  cos=float(np.median((Xh*X).sum(1)/np.linalg.norm(Xh,axis=1)/np.linalg.norm(X,axis=1))))
    R['loto'][s][t]=row
# 4. functional: bank messages under LOTO rank-k compression of B2^(p-1),B3^(p-1)
Qc=Wt('model.llm.middle_cycle_cross_pass_queries'); Kc=Wt('model.llm.middle_cycle_cross_pass_kv_queries')
R['bank']={}
for k in [8,16,32,64,128,256]:
  errs=[]; werr=[]
  for t in multi:
    S=D[t][0]
    for p in (1,2):
      bank=[S['B2^%d'%(p-1)],S['B3^%d'%(p-1)]]; bh=[]
      for b,nm in zip(bank,['B2^%d'%(p-1),'B3^%d'%(p-1)]):
        O=others(t,nm); mu,U=basis(O,k) if k<len(O) else (None,None)
        if U is None: break
        bh.append(recon(b,mu,U))
      if len(bh)<2: continue
      for j in range(12):
        for q in (Qc[2*j],Kc[2*j],Kc[2*j+1],Qc[2*j+1]):
          m,w=attn_res(bank,q); mh,wh=attn_res(bh,q)
          errs.append(np.linalg.norm(mh-m,axis=1)/np.linalg.norm(m,axis=1)); werr.append(np.abs(wh-w)[0])
  if errs:
    e=np.concatenate(errs); we=np.concatenate(werr)
    R['bank'][k]=dict(msgRelMed=float(np.median(e)),msgRelP95=float(np.percentile(e,95)),wAbsMed=float(np.median(we)),wAbsMax=float(we.max()))
# 5. functional: drafter context h (RedHat) when (a) each fc part compressed rank k, (b) h itself compressed rank k
R['fc']={}
NO=min(sum(R['N'][u] for u in multi if u!=t) for t in multi)
R['minOthersN']=NO
for k in [16,32,64,128,256]:
  if k>=NO: continue
  ea=[];eb=[]
  for t in multi:
    S=D[t][0]; parts=[]
    for nm in RHP:
      O=others(t,nm); mu,U=basis(O,k); parts.append(recon(S[nm],mu,U))
    ha=hfc(parts); O=others(t,'h_rh'); mu,U=basis(O,k); hb=recon(S['h_rh'],mu,U); h=S['h_rh']
    ea.append(np.linalg.norm(ha-h,axis=1)/np.linalg.norm(h,axis=1)); eb.append(np.linalg.norm(hb-h,axis=1)/np.linalg.norm(h,axis=1))
  R['fc'][k]=dict(partsRelMed=float(np.median(np.concatenate(ea))),hRelMed=float(np.median(np.concatenate(eb))),hRelP95=float(np.percentile(np.concatenate(eb),95)))
# 6. functional: head top-1 agreement and KL when y is compressed rank k (LOTO)
nw=bf2f(Wt('model.llm.norm.weight')) if Wt('model.llm.norm.weight').dtype==np.uint16 else Wt('model.llm.norm.weight'); U_=Wt('model.llm.unembed.weight'); Vv=200058
YK=[k for k in [16,32,64,128,256] if k<NO]; rows=[]; idx=[]
for t in multi:
  y=D[t][0]['y']; O=others(t,'y'); rows.append(y); 
  for k in YK: mu,U=basis(O,k); rows.append(recon(y,mu,U))
Y=np.concatenate(rows); Yn=(Y/rms(Y)*nw).astype(np.float32)
mx=np.full(len(Y),-1e30,np.float32); am=np.zeros(len(Y),int); L_all=[]
lse=np.zeros(len(Y)); # streaming logsumexp and argmax; store logits for KL vs base in chunks
ls=[]
for s0 in range(0,Vv,20000):
  e0=min(Vv,s0+20000); L=Yn@bf2f(U_[s0:e0]).T; L=30*np.tanh(L/30); ls.append(L.astype(np.float32))
L=np.concatenate(ls,1); del ls
off=0; R['head']={k:{'agree':0,'n':0,'kl':[]} for k in YK}
for t in multi:
  n=len(D[t][0]['y']); Lb=L[off:off+n]; off+=n
  Pb=np.exp(Lb-Lb.max(1,keepdims=True)); Pb/=Pb.sum(1,keepdims=True)
  for k in YK:
    Lk=L[off:off+n]; off+=n; lk=Lk-Lk.max(1,keepdims=True); lk-=np.log(np.exp(lk).sum(1,keepdims=True))
    R['head'][k]['agree']+=int((Lk.argmax(1)==Lb.argmax(1)).sum()); R['head'][k]['n']+=n
    R['head'][k]['kl']+=list((Pb*(np.log(Pb+1e-30)-lk)).sum(1))
for k in YK: kl=np.array(R['head'][k].pop('kl')); R['head'][k].update(klMed=float(np.median(kl)),klP95=float(np.percentile(kl,95)))
# 7. cross-state subspace overlap (pooled, k=32): can one basis serve several taps?
XS=['x0','B1','B2^1','B2^2','B3^1','B3^2','f4','f22','f40','f46','y','h_rh']
PB={s:basis(np.concatenate([D[t][0][s] for t in multi]),32)[1] for s in XS}
R['xstate']={a:{b:float((np.linalg.svd(PB[a]@PB[b].T,compute_uv=False)**2).mean()) for b in XS} for a in XS}
json.dump(R,open(out_path,'w'),indent=1,default=str)
# print summary
print('N',R['N'],'multi',multi)
print('%-6s %s'%('state','  '.join('%-16s'%t for t in tags+['pooled'])),'  (PR/r90/r99/top1)')
for s in SN: print('%-6s'%s,'  '.join('%5.1f/%3d/%3d/%.2f'%(d['PR'],d['r90'],d['r99'],d['top1']) for d in [R['spec'][s][t] for t in tags]+[R['spec'][s]['pooled']]),' slope %.2f meanShare %.2f'%(R['spec'][s]['pooled']['slope'],R['spec'][s]['pooled']['meanShare']))
print('angles meanCos2 k=4/8/16'); [print('%-6s'%s,[round(R['angles'][s][k]['meanCos2'] or -1,3) for k in (4,8,16)]) for s in SN]
print('LOTO capC (median over texts) per k',KS)
for s in SN: print('%-6s'%s,[round(float(np.median([R['loto'][s][t][k]['capC'] for t in multi if k in R['loto'][s][t]])),3) for k in KS if any(k in R['loto'][s][t] for t in multi)],
  'relErr',[round(float(np.median([R['loto'][s][t][k]['relErr'] for t in multi if k in R['loto'][s][t]])),3) for k in KS if any(k in R['loto'][s][t] for t in multi)])
print('xstate k=32 meanCos2'); print('      '+' '.join('%6s'%b for b in XS)); [print('%-6s'%a,' '.join('%6.2f'%R['xstate'][a][b] for b in XS)) for a in XS]
print('bank',R['bank']); print('fc',R['fc']); print('head',R['head'])
print('visit pooled PR/r90:',' '.join('%d:%.0f/%d'%(v,R['visit'][v]['pooled']['PR'],R['visit'][v]['pooled']['r90']) for v in range(48)))
