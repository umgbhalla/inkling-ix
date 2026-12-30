import numpy as np,json,struct,sys
# adversarial verifier 0: independent recompute of key claims of rotation / convergence / bank-routing lenses.
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs/'
MD='/Users/umang/models/Inkling-2-Mini-Instruct/'
CK=MD+'model-00001-of-00001.safetensors'
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def Wt(k,f32=True):
  m=H[k]; a,b=m['data_offsets']
  if m['dtype']=='F32': return np.array(np.memmap(CK,np.float32,'r',base+a,(b-a)//4)).reshape(m['shape'])
  u=np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
  return (np.asarray(u).astype(np.uint32)<<16).view(np.float32) if f32 else u
from tokenizers import Tokenizer
tok=Tokenizer.from_file(MD+'tokenizer.json')
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
def arw(src,q):  # attn_res weights, ops.py semantics
  X=np.stack(src); r=1/np.sqrt((X**2).mean(-1)+1e-6)
  l=(X@(q/np.sqrt(q.size)))*r; l=l-l.max(0); e=np.exp(l); return e/e.sum(0)
def armix(src,q):
  X=np.stack(src); r=1/np.sqrt((X**2).mean(-1,keepdims=True)+1e-6); w=arw(src,q)
  return (w[...,None]*r*X).sum(0)
def rank(a): return np.argsort(np.argsort(a)).astype(float)
def spear(a,b): return float(np.corrcoef(rank(a),rank(b))[0,1])
def pspear(a,b,c):
  ra,rb,rc=rank(a),rank(b),rank(c); X=np.c_[np.ones_like(rc),rc]
  res=lambda y: y-X@np.linalg.lstsq(X,y,rcond=None)[0]
  return float(np.corrcoef(res(ra),res(rb))[0,1])
def auc(score,lab):  # P(score_pos > score_neg)
  p=score[lab]; q=score[~lab]; return float(((p[:,None]>q[None,:]).mean()+0.5*(p[:,None]==q[None,:]).mean()))
U=Wt('model.llm.unembed.weight',False); V=U.shape[0]; NW=Wt('model.llm.norm.weight'); OQ=Wt('model.llm.attn_res.output_query')
def head(Y,toks,renorm=False):
  if renorm: Y=Y/np.sqrt((Y**2).mean(-1,keepdims=True)+1e-6)*NW
  Y=Y.astype(np.float32); T=len(Y); mx=np.full(T,-1e30); se=np.zeros(T); tgt=np.full(T,np.nan); am=np.zeros(T,int); nxt=np.array(list(toks[1:])+[-1])
  for s in range(0,V,25000):
    e=min(V,s+25000); L=(30*np.tanh((Y@((np.asarray(U[s:e]).astype(np.uint32)<<16).view(np.float32).T))/30)).astype(np.float64)
    lm=L.max(1); upd=lm>mx; am[upd]=s+L.argmax(1)[upd]
    m=np.maximum(mx,lm); se=se*np.exp(mx-m)+np.exp(L-m[:,None]).sum(1); mx=m
    hit=(nxt>=s)&(nxt<e); tgt[hit]=L[np.where(hit)[0],nxt[hit]-s]
  return (mx+np.log(se))-tgt, am
rmsn=lambda X: X/np.sqrt((X**2).mean(-1,keepdims=True)+1e-6)*NW
STOP=set('the a an of to in and or for on at by with from that this is was are be as it after'.split())
def cls(s):
  t=s.strip()
  if s.startswith('<|') and s.endswith('|>'): return 'special'
  if t=='': return 'space'
  if t.isdigit(): return 'digit'
  if t.isalpha(): return 'func' if t.lower() in STOP else 'content'
  if all(c in '.,;:!?"\'' for c in t): return 'punct'
  return 'sym'
MAIN=Wt('model.llm.middle_cycle_cross_pass_queries'); KV=Wt('model.llm.middle_cycle_cross_pass_kv_queries')
AQ={l:Wt('model.llm.attn_res.attn_queries.%d'%(l-1)) for l in range(18,24)}
out={}
for tag in sys.argv[1:]:
  Z=np.load(RUNS+tag+'.npz'); g=lambda v,k: Z['%02d.%s'%(v,k)].astype(np.float64)
  toks=[int(t) for t in Z['tokens']]; T=len(toks); strs=[tok.decode([t]) for t in toks]
  assert all(int(Z['%02d.layer'%v])==(v if v<6 else (6+(v-6)%12 if v<42 else v-24)) for v in range(48))
  x0=g(0,'partial_in'); B1=g(5,'partial_out'); B2=[g(11+12*p,'partial_out') for p in range(3)]; B3=[g(17+12*p,'partial_out') for p in range(3)]; B4=g(47,'partial_out'); y=Z['y'].astype(np.float64)
  # sanity: bank B2^p equals partial_in at pass p+1? (partial_in at L12 of pass p is B2^p)
  chk=float(max(np.abs(g(12+12*p,'partial_in')-B2[p]).max() for p in range(3)))
  yrec=rmsn(armix([x0,B1,B2[2],B3[2],B4],OQ)); ychk=float(np.abs(yrec-y).max()/np.abs(y).max())
  loss,am=head(y,toks); loss2,_=head(y,toks,True)
  R={'T':T,'B2chk':chk,'y_rel_err':ychk,'loss_mean':float(np.nanmean(loss)),'loss_mean_doublenorm':float(np.nanmean(loss2))}
  # sinks: independent rule = top-|B3^0| rms outliers (>3x median) plus token 0
  r0=np.sqrt((B3[0]**2).mean(-1)); sink=r0>3*np.median(r0); sink[0]=True
  R['sinks']=[strs[i] for i in np.where(sink)[0]]
  ns=~sink; c01=cos(B3[0],B3[1]); c12=cos(B3[1],B3[2])
  R['c01_med']=float(np.median(c01[ns])); R['c12_med']=float(np.median(c12[ns])); R['n_ns']=int(ns.sum()); R['n_lt04']=int((c12[ns]<0.4).sum())
  R['c12_incl_sinks_med']=float(np.median(c12[1:]))
  # massive-dim free cos
  keep=np.ones(2304,bool); keep[[2027,2230,378]]=False
  R['c12_nomassive_med']=float(np.median(cos(B3[1][ns][:,keep],B3[2][ns][:,keep])))
  # coda attn weight on B3^2 (index 3), all queries for global layers
  wl={}
  for l in range(18,24):
    q=np.atleast_2d(AQ[l]); pin=g(l+24,'partial_in')
    src=[x0,B1,B2[2],B3[2]] if l==18 else [x0,B1,B2[2],B3[2],pin]
    wl[l]=[float(np.median(arw(src,qq)[3][ns])) for qq in q]
  R['coda_attn_wB3']=wl
  wo=arw([x0,B1,B2[2],B3[2],B4],OQ); R['oq_w_med']=[float(np.median(wo[i][ns])) for i in range(5)]
  # rotation vs loss, excluding last token and sinks
  idx=np.where(ns)[0]; idx=idx[idx<T-1]; pos=idx.astype(float)
  R['rho_c12_loss']=spear(c12[idx],loss[idx]); R['prho_c12_loss_pos']=pspear(c12[idx],loss[idx],pos)
  R['prho_c12_loss2_pos']=pspear(c12[idx],loss2[idx],pos)
  # convergence: B2 ratio
  rB2=np.linalg.norm(B2[2]-B2[1],axis=-1)/np.linalg.norm(B2[1]-B2[0],axis=-1)
  rB3=np.linalg.norm(B3[2]-B3[1],axis=-1)/np.linalg.norm(B3[1]-B3[0],axis=-1)
  i2=np.arange(1,T-1)
  R['rB2_med']=float(np.median(rB2[i2])); R['rB3_med']=float(np.median(rB3[i2]))
  R['rho_rB2_loss']=spear(rB2[i2],loss[i2]); R['prho_rB2_loss_pos']=pspear(rB2[i2],loss[i2],i2.astype(float))
  lab=loss[i2]<np.median(loss[i2]); R['auc_lowrB2_lowloss']=auc(-rB2[i2],lab)
  # exits
  fin=am
  ag={}
  for p in range(3):
    ye=rmsn(armix([x0,B1,B2[p],B3[p]],OQ)); _,a=head(ye,toks); ag['exit%d'%p]=float((a[i2]==fin[i2]).mean())
  _,a=head(rmsn(B4),toks); ag['B4']=float((a[i2]==fin[i2]).mean())
  _,a=head(rmsn(B3[2]),toks); ag['B3^2_direct']=float((a[i2]==fin[i2]).mean())
  R['exit_agree']=ag
  # bank routing: w_B2 per route
  W2={}
  for p in (1,2):
    bank=[B2[p-1],B3[p-1]]
    for L in range(6,18):
      j=2*(L-6)
      for nm,q in (('attn',MAIN[j]),('mlp',MAIN[j+1]),('k',KV[j]),('v',KV[j+1])):
        W2['p%d_L%d_%s'%(p,L,nm)]=arw(bank,q)[0]
  c=np.array([cls(s) for s in strs])
  R['cls_counts']={k:int((c[1:]==k).sum()) for k in set(c)}
  R['_rows']=dict(tag=[tag]*(T-1),cls=list(c[1:]),loss=list(np.nan_to_num(loss[1:],nan=-1)),c12=list(c12[1:]),rB2=list(rB2[1:]),sink=list(sink[1:].astype(int)),
     **{k:list(v[1:]) for k,v in W2.items()})
  # t5 repeat
  if tag=='t5_rep64':
    a=strs.index(' committee'); b=strs.index(' committee',a+1); Lr=0
    while b+Lr<T and toks[a+Lr]==toks[b+Lr]: Lr+=1
    c1=np.arange(a,a+Lr); c2=np.arange(b,b+Lr); m=(c2<T-1)
    c1,c2=c1[m],c2[m]
    R['rep']=dict(span=Lr,n=int(len(c1)),loss=[float(loss[c1].mean()),float(loss[c2].mean())],
      rB2_med=[float(np.median(rB2[c1])),float(np.median(rB2[c2]))],rB2_lower=int((rB2[c2]<rB2[c1]).sum()),
      c12_med=[float(np.median(c12[c1])),float(np.median(c12[c2]))],c12_lower=int((c12[c2]<c12[c1]).sum()),
      frac_routes_toward_B3=float(np.mean([ (W2[k][c2]<W2[k][c1]).mean() for k in W2])),
      frac_routes_meanshift_B3=float(np.mean([W2[k][c2].mean()<W2[k][c1].mean() for k in W2])),
      wB2_pooled=[float(np.mean([W2[k][c1].mean() for k in W2])),float(np.mean([W2[k][c2].mean() for k in W2]))])
  out[tag]=R
json.dump(out,open(sys.argv[0].replace('.py','.json'),'w'),default=float)
for t,R in out.items():
  print(t,{k:v for k,v in R.items() if k!='_rows'})
