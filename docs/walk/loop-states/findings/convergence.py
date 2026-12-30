#!/usr/bin/env python3
"""H2 lens 'convergence': per-token pass-delta ratios vs next-token loss / token type,
repeat-copy comparison, and exit-after-pass logit lens. CPU numpy only; reads traces.
usage: convergence.py TAG [TAG ...]   (writes JSON summary to stdout and findings/convergence_<tag>.json)"""
import numpy as np, json, struct, sys, os
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
OUT=os.path.dirname(os.path.abspath(__file__))
MD='/Users/umang/models/Inkling-2-Mini-Instruct'
CK=MD+'/model-00001-of-00001.safetensors'
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def Wt(k):
  m=H[k]; a,b=m['data_offsets']
  if m['dtype']=='F32': return np.array(np.memmap(CK,np.float32,'r',base+a,(b-a)//4)).reshape(m['shape'])
  return np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
def bf2f(u): return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)
def f32(k):
  x=Wt(k); return x if x.dtype==np.float32 else bf2f(x)
from tokenizers import Tokenizer
tok=Tokenizer.from_file(MD+'/tokenizer.json')
V=200058; U=Wt('model.llm.unembed.weight'); NW=f32('model.llm.norm.weight'); OQ=f32('model.llm.attn_res.output_query')
EPS=1e-6
def rstd(x): return 1/np.sqrt((x*x).mean(-1,keepdims=True)+EPS)
def attn_res(srcs,q):  # ops.attn_res, single query
  X=np.stack(srcs); r=rstd(X); l=(X@(q/np.sqrt(q.size)))[...,None]*r; e=np.exp(l-l.max(0)); return (e*r*X).sum(0)/e.sum(0)
def head_stats(rows, Pf=None, logPf=None, tgt=None):
  """rows [N,H] already normed. returns argmax, lse, target logit, sum Pf*L (if Pf), top1 prob"""
  N=len(rows); best=np.full(N,-1e30); arg=np.zeros(N,int); m=np.full(N,-1e30); s=np.zeros(N); tl=np.zeros(N); pl=np.zeros(N)
  R=rows.astype(np.float32); CH=20000
  for a in range(0,V,CH):
    b=min(V,a+CH); L=(R@bf2f(U[a:b]).T).astype(np.float64); L=30*np.tanh(L/30)
    cm=L.max(1); ca=L.argmax(1)+a; up=cm>best; best[up]=cm[up]; arg[up]=ca[up]
    nm=np.maximum(m,cm); s=s*np.exp(m-nm)+np.exp(L-nm[:,None]).sum(1); m=nm
    if tgt is not None:
      inr=(tgt>=a)&(tgt<b); tl[inr]=L[inr,tgt[inr]-a]
    if Pf is not None: pl+=(Pf(a,b)*L).sum(1)
  lse=m+np.log(s); return dict(arg=arg,lse=lse,tl=tl,pl=pl,p1=np.exp(best-lse))
def ttype(s,t):
  if s.startswith('<|') and s.endswith('|>'): return 'special'
  st=s.strip()
  if st=='' : return 'space'
  if st.isdigit(): return 'digit'
  if all(not c.isalnum() for c in st): return 'punct'
  if s[0] in ' \n\t': return 'word_start'
  return 'word_cont'
def spear(a,b):
  ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
def auc(score,label):  # P(score_pos > score_neg)
  pos=score[label]; neg=score[~label]
  if len(pos)==0 or len(neg)==0: return float('nan')
  return float(((pos[:,None]>neg[None,:]).mean()+0.5*(pos[:,None]==neg[None,:]).mean()))
def cos(a,b): return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
nrm=lambda x: np.linalg.norm(x,axis=-1)
def analyse(tag):
  Z=np.load(f'{RUNS}/{tag}.npz'); g=lambda v,k: Z['%02d.%s'%(v,k)].astype(np.float64)
  toks=[int(t) for t in Z['tokens']]; T=len(toks); strs=[tok.decode([t]) for t in toks]
  x0=g(0,'partial_in'); B1=g(5,'partial_out')
  B2=[g(11+12*p,'partial_out') for p in range(3)]; B3=[g(17+12*p,'partial_out') for p in range(3)]
  B4=g(47,'partial_out'); y=Z['y'].astype(np.float64)
  assert np.abs(g(42,'partial_in')-B3[2]).max()==0
  M={}
  for nm,S in (('B2',B2),('B3',B3)):
    d01=S[1]-S[0]; d12=S[2]-S[1]
    M[nm+'_ratio']=nrm(d12)/nrm(d01); M[nm+'_relD12']=nrm(d12)/nrm(S[1]); M[nm+'_relD01']=nrm(d01)/nrm(S[0])
    M[nm+'_cos12']=cos(S[1],S[2]); M[nm+'_cosd']=cos(d01,d12)
  # final head: loss on next token
  tgt=np.array(toks[1:]+[0]); fin=head_stats(y.astype(np.float32),tgt=tgt)
  loss=(fin['lse']-fin['tl'])[:T-1]; top1=fin['arg']; hit=(top1[:T-1]==tgt[:T-1])
  # cache final probs for KL: recompute chunkwise
  Yr=y.astype(np.float32)
  def Pf(a,b):
    L=30*np.tanh((Yr@bf2f(U[a:b]).T).astype(np.float64)/30); return np.exp(L-fin['lse'][:,None])
  # lens rows
  rn=lambda X: X*rstd(X)*NW
  lens={'exit0':attn_res([x0,B1,B2[0],B3[0]],OQ),'exit1':attn_res([x0,B1,B2[1],B3[1]],OQ),'exit2':attn_res([x0,B1,B2[2],B3[2]],OQ),
        'B3^2':B3[2],'B4':B4,'f46':g(46,'partial_out'),'coda_noB4':attn_res([x0,B1,B2[2],B3[2]],OQ)}
  del lens['coda_noB4']
  names=list(lens); rows=np.concatenate([rn(lens[k]) for k in names])
  # entropy of final: H = lse - sum P L
  hs=head_stats(rows,Pf=lambda a,b: np.tile(Pf(a,b),(len(names),1)),tgt=np.tile(tgt,len(names)))
  sPL=head_stats(Yr,Pf=Pf)['pl']; Hf=fin['lse']-sPL
  LENS={}
  for i,k in enumerate(names):
    sl=slice(i*T,(i+1)*T); arg=hs['arg'][sl]; kl=(sPL-fin['lse'])-(hs['pl'][sl]-hs['lse'][sl])
    lloss=(hs['lse'][sl]-hs['tl'][sl])[:T-1]
    LENS[k]=dict(arg=arg,kl=kl,loss=lloss,agree=(arg==top1))
  idx=np.arange(1,T-1)  # skip token 0 (BOS / sink) and the last (no target)
  types=[ttype(strs[t],t) for t in range(T)]
  R=dict(tag=tag,T=T,loss_mean=float(loss[idx].mean()),top1_next=float(hit[idx].mean()),n=len(idx))
  R['median']={k:float(np.median(v[idx])) for k,v in M.items()}
  R['spearman_vs_loss']={k:spear(v[idx],loss[idx]) for k,v in M.items()}
  R['spearman_vs_entropy']={k:spear(v[idx],Hf[idx]) for k,v in M.items()}
  lowloss=loss[idx]<np.median(loss[idx])
  R['auc_low_ratio_predicts_lowloss']={k:auc(-M[k][idx],lowloss) for k in ('B2_ratio','B3_ratio','B2_relD12','B3_relD12','B2_cos12','B3_cos12')}
  R['auc_low_ratio_predicts_lowloss']['B2_cos12']=auc(M['B2_cos12'][idx],lowloss); R['auc_low_ratio_predicts_lowloss']['B3_cos12']=auc(M['B3_cos12'][idx],lowloss)
  R['auc_baseline_final_top1prob']=auc(fin['p1'][idx],lowloss)
  # adaptive exit: does exit1 agree with final? predicted by B2/B3 ratio?
  R['lens']={}
  for k,L in LENS.items():
    R['lens'][k]=dict(agree_final=float(L['agree'][idx].mean()),next_hit=float((L['arg'][idx]==tgt[idx]).mean()),
       KL_med=float(np.median(L['kl'][idx])),loss_mean=float(L['loss'][idx].mean()))
  for k in ('exit1','exit2'):
    ag=LENS[k]['agree'][idx]
    R['lens'][k]['auc_ratio_predicts_agree']={m:auc(-M[m][idx],ag) for m in ('B2_ratio','B3_ratio','B3_relD12')}
    R['lens'][k]['auc_finalp1_predicts_agree']=auc(fin['p1'][idx],ag)
    R['lens'][k]['auc_exit0agree_predicts_agree']=auc(LENS['exit0']['agree'][idx].astype(float),ag)
  # confidence-gated exit oracle: exit after pass 1 when exit1 lens top1-prob proxy unavailable; use agreement rates by final-entropy tercile
  ter=np.argsort(np.argsort(Hf[idx]))*3//len(idx)
  R['exit1_agree_by_entropy_tercile']=[float(LENS['exit1']['agree'][idx][ter==j].mean()) for j in range(3)]
  R['ratio_by_entropy_tercile']={m:[float(np.median(M[m][idx][ter==j])) for j in range(3)] for m in ('B2_ratio','B3_ratio')}
  # by type
  bt={}
  for ty in sorted(set(types[i] for i in idx)):
    sel=np.array([types[i]==ty for i in idx])
    bt[ty]=dict(n=int(sel.sum()),B2_ratio=float(np.median(M['B2_ratio'][idx][sel])),B3_ratio=float(np.median(M['B3_ratio'][idx][sel])),
                B3_cos12=float(np.median(M['B3_cos12'][idx][sel])),loss=float(loss[idx][sel].mean()),exit1_agree=float(LENS['exit1']['agree'][idx][sel].mean()))
  R['by_type']=bt
  # repeat: find longest repeated token span (n>=8)
  best=(0,0,0)
  for i in range(1,T):
    for j in range(i+1,T):
      k=0
      while j+k<T and toks[i+k]==toks[j+k] and i+k<j: k+=1
      if k>best[0]: best=(k,i,j)
  if best[0]>=8:
    k,i,j=best; c1=np.arange(i+1,i+k-1); c2=np.arange(j+1,j+k-1); c2=c2[c2<T-1]; c1=c1[:len(c2)]
    rep=dict(span_len=k,start1=i,start2=j,text=tok.decode(toks[i:i+k]),n_pairs=len(c1))
    for m in ('B2_ratio','B3_ratio','B2_relD12','B3_relD12','B3_cos12','B2_cos12'):
      a=M[m][c1]; b=M[m][c2]; rep[m]=dict(copy1_med=float(np.median(a)),copy2_med=float(np.median(b)),frac_copy2_lower=float((b<a).mean()))
    rep['loss']=dict(copy1=float(loss[c1].mean()),copy2=float(loss[c2].mean()))
    for e in ('exit0','exit1','exit2'): rep[e+'_agree']=dict(copy1=float(LENS[e]['agree'][c1].mean()),copy2=float(LENS[e]['agree'][c2].mean()))
    rep['spearman_ratio_vs_loss_within_copy2']={m:spear(M[m][c2],loss[c2]) for m in ('B2_ratio','B3_ratio')}
    R['repeat']=rep
  # per-token table for the md
  R['per_token']=[dict(t=int(t),s=strs[t],nxt=strs[t+1],type=types[t],loss=round(float(loss[t]),3),B2r=round(float(M['B2_ratio'][t]),3),B3r=round(float(M['B3_ratio'][t]),3),
      B3cos=round(float(M['B3_cos12'][t]),3),e0=bool(LENS['exit0']['agree'][t]),e1=bool(LENS['exit1']['agree'][t]),e2=bool(LENS['exit2']['agree'][t])) for t in range(T-1)]
  return R
if __name__=='__main__':
  for tag in sys.argv[1:]:
    R=analyse(tag); json.dump(R,open(f'{OUT}/convergence_{tag}.json','w'),indent=1)
    S={k:v for k,v in R.items() if k!='per_token'}; print(json.dumps(S))
