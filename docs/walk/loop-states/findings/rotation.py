import numpy as np,json,struct,sys,os
# lens "rotation" (H1): B3 pass-2 rotation universality, massive-dim share, coda read of B3^2, B2 oscillation.
# usage: python -I rotation.py OUT.json tag1 tag2 ...   (read-only on traces + checkpoint)
np.set_printoptions(precision=3,suppress=True,linewidth=200)
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs/'
MD='/Users/umang/models/Inkling-2-Mini-Instruct/'
CK=MD+'model-00001-of-00001.safetensors'
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def W(k):
  m=H[k]; a,b=m['data_offsets']
  if m['dtype']=='F32': return np.array(np.memmap(CK,np.float32,'r',base+a,(b-a)//4)).reshape(m['shape'])
  return np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
def bf2f(u): return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)
from tokenizers import Tokenizer
tok=Tokenizer.from_file(MD+'tokenizer.json')
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
rms=lambda s: np.sqrt((s**2).mean(-1))
def ar_w(src,q):
  X=np.stack(src); r=1/np.sqrt((X**2).mean(-1)+1e-6)
  l=np.einsum('nth,h->nt',X,q/np.sqrt(2304.))*r; l-=l.max(0); e=np.exp(l); return e/e.sum(0)
OQ=W('model.llm.attn_res.output_query')
AQ={l:(lambda q:q[0] if q.ndim==2 else q)(W('model.llm.attn_res.attn_queries.%d'%(l-1))) for l in range(18,24)}
MQ={l:W('model.llm.attn_res.mlp_queries.%d'%l) for l in range(18,24)}
nw=bf2f(W('model.llm.norm.weight')); U=W('model.llm.unembed.weight'); V=U.shape[0]
def nll(y,toks):
  Xn=(y/np.sqrt((y**2).mean(-1,keepdims=True)+1e-6)*nw).astype(np.float32)
  mx=np.full(len(y),-1e30); se=np.zeros(len(y)); tgt=np.full(len(y),np.nan)
  nxt=np.array(list(toks[1:])+[-1])
  for s in range(0,V,20000):
    e=min(V,s+20000); L=30*np.tanh((Xn@bf2f(U[s:e]).T)/30).astype(np.float64)
    m=np.maximum(mx,L.max(1)); se=se*np.exp(mx-m)+np.exp(L-m[:,None]).sum(1); mx=m
    hit=(nxt>=s)&(nxt<e); tgt[hit]=L[np.where(hit)[0],nxt[hit]-s]
  return (mx+np.log(se))-tgt   # nan at last token
def cls(s):
  if s.startswith('<|') and s.endswith('|>'): return 'special'
  t=s.strip()
  if t=='' : return 'space'
  if any(c.isdigit() for c in t): return 'digit'
  if all(not c.isalnum() for c in t): return 'punct'
  return 'word'
def q(a): a=np.asarray(a); return dict(min=float(a.min()),p10=float(np.percentile(a,10)),med=float(np.median(a)),p90=float(np.percentile(a,90)),max=float(a.max()))
out={}; means={}
for tag in sys.argv[2:]:
  Z=np.load(RUNS+tag+'.npz')
  g=lambda v,k: Z['%02d.%s'%(v,k)].astype(np.float64)
  toks=[int(t) for t in Z['tokens']]; T=len(toks); strs=[tok.decode([t]) for t in toks]
  x0=g(0,'partial_in'); B1=g(5,'partial_out')
  B2=[g(11+12*p,'partial_out') for p in range(3)]; B3=[g(17+12*p,'partial_out') for p in range(3)]
  B4=g(47,'partial_out'); y=Z['y'].astype(np.float64)
  assert np.abs(g(42,'partial_in')-B3[2]).max()==0
  # sinks: token 0 always; plus any token with B3^0 rms > 2x median
  r0=rms(B3[0]); sink=np.zeros(T,bool); sink[0]=True; sink|=r0>2*np.median(r0)
  ns=~sink; idx=np.where(ns)[0]
  R={'T':T,'sinks':[(int(i),strs[i]) for i in np.where(sink)[0]],'sink_rms_ratio_B3^0':[float(r0[i]/np.median(r0)) for i in np.where(sink)[0]]}
  c01=cos(B3[0],B3[1]); c12=cos(B3[1],B3[2]); c02=cos(B3[0],B3[2])
  R['B3_cos01']=q(c01[ns]); R['B3_cos12']=q(c12[ns]); R['B3_cos02']=q(c02[ns])
  R['B3_cos12_frac_lt0.4']=float((c12[ns]<0.4).mean()); R['B3_cos12_sink']=[float(c12[i]) for i in np.where(sink)[0]]
  d01=B3[1]-B3[0]; d12=B3[2]-B3[1]
  R['B3_step_ratio']=q((np.linalg.norm(d12,axis=-1)/np.linalg.norm(d01,axis=-1))[ns])
  R['B3_relD12']=q((np.linalg.norm(d12,axis=-1)/np.linalg.norm(B3[1],axis=-1))[ns])
  R['B3_norm_ratio21']=q((np.linalg.norm(B3[2],axis=-1)/np.linalg.norm(B3[1],axis=-1))[ns])
  # centred (token-specific part) rotation
  C=[S[ns]-S[ns].mean(0) for S in B3]
  R['B3c_cos01']=q(cos(C[0],C[1])); R['B3c_cos12']=q(cos(C[1],C[2]))
  # common-mode: cos of token-mean vectors
  mu=[S[ns].mean(0) for S in B3]; R['B3mean_cos01']=float(cos(mu[0],mu[1])); R['B3mean_cos12']=float(cos(mu[1],mu[2]))
  # is the pass-2 step a shared direction? mean pairwise cos of d12 across tokens, and cos of d12 to -mu1 (removal of common mode)
  dn=d12[ns]/np.linalg.norm(d12[ns],axis=-1,keepdims=True); Cm=dn@dn.T; m=len(dn)
  R['d12_meanpaircos']=float((Cm.sum()-m)/(m*(m-1)))
  R['d12_cos_to_-B3^1']=q(cos(d12[ns],-B3[1][ns]))
  # massive dims: per state top-3 by mean|x| over non-sink tokens, share of squared norm
  for nm,S in (('B3^0',B3[0]),('B3^1',B3[1]),('B3^2',B3[2]),('B2^0',B2[0]),('B2^1',B2[1]),('B2^2',B2[2]),('B4',B4),('y',y)):
    X=S[ns]; top=np.argsort(-np.abs(X).mean(0))[:3]
    pt=(X[:,top]**2).sum(1)/(X**2).sum(1)
    R['mass_'+nm]={'dims':[int(t) for t in top],'share':float((X[:,top]**2).sum()/(X**2).sum()),'tok_share':q(pt)}
  # share of B3^2 energy in B3^0's top-3 dims, per token
  t0=R['mass_B3^0']['dims']; R['B3^2_share_in_B3^0dims']=q((B3[2][ns][:,t0]**2).sum(1)/(B3[2][ns]**2).sum(1))
  R['B3^1_share_in_B3^0dims']=q((B3[1][ns][:,t0]**2).sum(1)/(B3[1][ns]**2).sum(1))
  # cos after removing the 3 massive dims of B3^0 (is the rotation just the massive-dim drop?)
  keep=np.ones(2304,bool); keep[t0]=False
  R['B3_cos12_nomassive']=q(cos(B3[1][ns][:,keep],B3[2][ns][:,keep])); R['B3_cos01_nomassive']=q(cos(B3[0][ns][:,keep],B3[1][ns][:,keep]))
  # coda reads B3^2: AttnRes weights
  coda={}
  for l in range(18,24):
    v=42+l-18; P=g(v,'partial_in'); A=g(v,'A')
    if l==18:
      wa=ar_w([x0,B1,B2[2],P],AQ[l]); ia=3   # P==B3^2
      wm=ar_w([x0,B1,B2[2],P,A],MQ[l]); im=3
    else:
      wa=ar_w([x0,B1,B2[2],B3[2],P],AQ[l]); ia=3
      wm=ar_w([x0,B1,B2[2],B3[2],P+A],MQ[l]); im=3
    coda['L%d'%l]={'attn_w_B3^2':q(wa[ia][ns]),'mlp_w_B3^2':q(wm[im][ns]),'attn_w_B2^2':float(wa[2][ns].mean()),'attn_w_all_mean':[float(x) for x in wa[:,ns].mean(1)]}
  wo=ar_w([x0,B1,B2[2],B3[2],B4],OQ); coda['out_w']=[float(x) for x in wo[:,ns].mean(1)]; coda['out_w_B3^2']=q(wo[3][ns])
  R['coda']=coda
  # B2 / B3 oscillation: sign of cos(d01,d12)
  for nm,S in (('B2',B2),('B3',B3)):
    e01=S[1]-S[0]; e12=S[2]-S[1]; cd=cos(e01,e12)[ns]
    R[nm+'_stepcos']=q(cd); R[nm+'_stepcos_frac_neg']=float((cd<0).mean())
    R[nm+'_cos01']=q(cos(S[0],S[1])[ns]); R[nm+'_cos12']=q(cos(S[1],S[2])[ns])
    R[nm+'_step_ratio']=q((np.linalg.norm(e12,axis=-1)/np.linalg.norm(e01,axis=-1))[ns])
  # per-token vs loss, class, position
  L=nll(y,toks); R['loss_mean']=float(np.nanmean(L[ns]))
  ok=ns&~np.isnan(L)
  def sp(a,b):
    ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
  R['spearman_c12_vs_nll']=sp(c12[ok],L[ok]); R['spearman_c12_vs_pos']=sp(c12[ns],np.arange(T)[ns])
  R['spearman_B2stepcos_vs_nll']=sp(cos(B2[1]-B2[0],B2[2]-B2[1])[ok],L[ok])
  cl=np.array([cls(s) for s in strs]); R['c12_by_class']={c:{'n':int(((cl==c)&ns).sum()),'med':float(np.median(c12[(cl==c)&ns]))} for c in sorted(set(cl[ns]))}
  R['per_token']=[[i,strs[i],round(float(c01[i]),3),round(float(c12[i]),3),round(float(cos(B2[1]-B2[0],B2[2]-B2[1])[i]),3),None if np.isnan(L[i]) else round(float(L[i]),2)] for i in range(T)]
  low=np.argsort(c12+sink*9)[:3]; high=np.argsort(-(c12-sink*9))[:3]
  R['c12_lowest']=[(int(i),strs[i],float(c12[i])) for i in low]; R['c12_highest']=[(int(i),strs[i],float(c12[i])) for i in high]
  means[tag]=[m_.copy() for m_ in mu]+[d12[ns].mean(0)]
  out[tag]=R
  print('==',tag,'T',T,'sinks',R['sinks'],'| B3 cos01 med %.3f cos12 med %.3f max %.3f frac<0.4 %.2f | top3 B3^0 %.3f B3^1 %.3f B3^2 %.3f | B2 stepcos med %.3f fracneg %.2f | coda L18 attn B3^2 %.2f'%(
    R['B3_cos01']['med'],R['B3_cos12']['med'],R['B3_cos12']['max'],R['B3_cos12_frac_lt0.4'],R['mass_B3^0']['share'],R['mass_B3^1']['share'],R['mass_B3^2']['share'],R['B2_stepcos']['med'],R['B2_stepcos_frac_neg'],coda['L18']['attn_w_B3^2']['med']),flush=True)
# cross-text: are common modes and pass-2 step directions shared across texts?
tags=list(means); X={}
for k,nm in enumerate(['mu0','mu1','mu2','d12']):
  X[nm]=[[float(cos(means[a][k],means[b][k])) for b in tags] for a in tags]
out['_cross']={'tags':tags,**X}
json.dump(out,open(sys.argv[1],'w'),indent=1)
print('cross d12',np.array(X['d12']).round(3)); print('cross mu2',np.array(X['mu2']).round(3)); print('cross mu1',np.array(X['mu1']).round(3))
