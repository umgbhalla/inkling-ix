# tap-probes (H4): ridge probes from hidden states to the unembed rows of the next k tokens, leave-one-text-out.
# usage: python -I tap_probes.py OUT.json tag1 tag2 ...   (one tag: smoke mode, the text is cut in two halves)
import sys, json, struct, time, numpy as np
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
VOCAB=200058; KMAX=4; NCAND=16384; SEED=0
LAMS=np.logspace(-3,3,13)          # times mean diag of the train kernel
out_path, tags = sys.argv[1], sys.argv[2:]
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def wmap(k):
    m=H[k]; a,b=m['data_offsets']; return np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
bf=lambda u: (np.asarray(u).astype(np.uint32)<<16).view(np.float32).astype(np.float64)
U=wmap('model.llm.unembed.weight'); NW=bf(wmap('model.llm.norm.weight'))
STATE_KEYS={'x0':'00.partial_in','tap4':'04.partial_out','B1':'05.partial_out','B2^0':'11.partial_out','B3^0':'17.partial_out',
 'tap22':'22.partial_out','B2^1':'23.partial_out','B3^1':'29.partial_out','B2^2':'35.partial_out','tap40':'40.partial_out',
 'B3^2':'41.partial_out','f46':'46.partial_out','B4':'47.partial_out','y':'y'}
SINGLE=list(STATE_KEYS)
COMBOS={**{'y+'+s:['y',s] for s in SINGLE if s!='y'}, 'inc[4,22,40,y]':['tap4','tap22','tap40','y'],
 'rh[x0,40,41,46,y]':['x0','tap40','B3^2','f46','y'], 'all14':SINGLE}
FEATS={**{s:[s] for s in SINGLE}, **COMBOS}
texts=[]
for tg in tags:
    d=np.load(f'{RUNS}/{tg}.npz'); toks=d['tokens'].astype(np.int64)
    S={k:d[v].astype(np.float64) for k,v in STATE_KEYS.items()}
    texts.append((tg,toks,S))
if len(texts)==1:   # smoke: two halves
    tg,toks,S=texts[0]; h=len(toks)//2
    texts=[(tg+'_a',toks,{k:v for k,v in S.items()},(1,h)),(tg+'_b',toks,S,(h,len(toks)-KMAX))]
else:
    texts=[(tg,toks,S,(1,len(toks)-KMAX)) for tg,toks,S in texts]
# positions: inputs t in [lo,hi), common for all k, BOS/sink position 0 excluded; target token toks[t+k]
allt=np.unique(np.concatenate([tk for _,tk,_,_ in texts]))
rng=np.random.default_rng(SEED); cand=np.unique(np.concatenate([allt, rng.choice(VOCAB,NCAND,replace=False)]))
Uc=bf(U[cand]); Ucn=Uc/np.linalg.norm(Uc,axis=1,keepdims=True); cidx={int(t):i for i,t in enumerate(cand)}
def tgt(toks,ts,k): return Ucn[[cidx[int(toks[t+k])] for t in ts]]
data=[]
for tg,toks,S,(lo,hi) in texts:
    ts=np.arange(lo,hi)
    data.append(dict(tag=tg, ts=ts, toks=toks, X={k:S[k][ts] for k in SINGLE}, Y={k:tgt(toks,ts,k) for k in range(1,KMAX+1)},
                     tid={k:np.array([cidx[int(toks[t+k])] for t in ts]) for k in range(1,KMAX+1)}))
# real head, k=1 ceiling on the full vocab: rank of the true next token under logits of y
def head_rank(y, true):
    ranks=np.zeros(len(y),np.int64); tl=np.einsum('th,th->t', y, bf(U[true]))
    for a in range(0,VOCAB,25000):
        L=y@bf(U[a:min(a+25000,VOCAB)]).T; ranks+=(L>tl[:,None]).sum(1)
    return ranks
ceiling={}
for D in data:
    tr=np.array([int(D['toks'][t+1]) for t in D['ts']]); r=head_rank(D['X']['y'],tr)
    ceiling[D['tag']]=dict(top1=float((r==0).mean()), top5=float((r<5).mean()), mrr=float((1/(r+1)).mean()), med=float(np.median(r)))
def prep(Xtr,Xte,mode):
    mu=Xtr.mean(0)
    if mode=='z': sd=Xtr.std(0)+1e-6*Xtr.std()
    else: sd=np.sqrt(((Xtr-mu)**2).mean())   # one scalar per state: keeps massive dims dominant
    return (Xtr-mu)/sd,(Xte-mu)/sd
def build(Ds,fs,mode,Dte):
    A=[];B=[]
    for s in fs:
        Xtr=np.concatenate([D['X'][s] for D in Ds]); a,b=prep(Xtr,Dte['X'][s],mode)
        sc=np.sqrt((a**2).sum(1).mean()); A.append(a/sc); B.append(b/sc)     # each part equal weight
    return np.concatenate(A,1),np.concatenate(B,1)
def ridge_fit_pred(Xtr,Ytr,Xte,lam):
    K=Xtr@Xtr.T; s,V=np.linalg.eigh(K); m=Ytr.mean(0); VtY=V.T@(Ytr-m); Kte=Xte@Xtr.T; md=np.trace(K)/len(K)
    return [m+Kte@(V@(VtY/(s+l*md)[:,None])) for l in np.atleast_1d(lam)]
def cosr(P,Y): return (P*Y).sum(1)/np.linalg.norm(P,axis=1)/np.linalg.norm(Y,axis=1)
MU=Ucn.mean(0)   # common direction of all unit unembed rows: removed for ccos (token-specific cosine)
def evalP(P,Y,tid):
    Pn=P/np.linalg.norm(P,axis=1,keepdims=True); C=Pn@Ucn.T; tc=C[np.arange(len(P)),tid]; r=(C>tc[:,None]).sum(1)
    return dict(cos=float(cosr(P,Y).mean()), ccos=float(cosr(P-MU*(Pn@MU)[:,None]/(MU@MU),Y-MU).mean()), top1=float((r==0).mean()), top5=float((r<5).mean()), mrr=float((1/(r+1)).mean()), r=r)
res={}; t0=time.time()
MODES=('z','g')
for mode in MODES:
  for fn,fs in FEATS.items():
    if mode=='g' and fn not in SINGLE and not fn.startswith('y+') : continue
    for k in range(1,KMAX+1):
      per={}
      for i,Dte in enumerate(data):
        tr=[D for j,D in enumerate(data) if j!=i]
        # nested LOTO for lambda on the train texts
        if len(tr)>=2:
          err=np.zeros(len(LAMS))
          for j,Dv in enumerate(tr):
            tr2=[D for jj,D in enumerate(tr) if jj!=j]; a,b=build(tr2,fs,mode,Dv)
            Ps=ridge_fit_pred(a,np.concatenate([D['Y'][k] for D in tr2]),b,LAMS)
            err+=np.array([-cosr(P,Dv['Y'][k]).mean() for P in Ps])
          lam=LAMS[err.argmin()]
        else: lam=1.0
        a,b=build(tr,fs,mode,Dte); P=ridge_fit_pred(a,np.concatenate([D['Y'][k] for D in tr]),b,lam)[0]
        e=evalP(P,Dte['Y'][k],Dte['tid'][k]); e['lam']=float(lam); e.pop('r'); per[Dte['tag']]=e
      res[f'{mode}|{fn}|k{k}']=per
    print(mode,fn,'%.0fs'%(time.time()-t0),flush=True)
# family L+S: zero-shot y-lens (unit y, scaled by a least-squares scalar) plus a ridge correction from S fitted on the residual.
# lambda grid includes inf (no correction), chosen by nested LOTO. This is the drafter question: does S add to y?
ul=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
LAMS2=list(LAMS)+[np.inf]
def lfit(Ds,k):
    Bt=np.concatenate([ul(D['X']['y']) for D in Ds]); Yt=np.concatenate([D['Y'][k] for D in Ds]); a=(Bt*Yt).sum()/(Bt*Bt).sum(); return a,Bt,Yt
def lpred(Ds,fs,Dte,k,lams):
    a,Bt,Yt=lfit(Ds,k); base=a*ul(Dte['X']['y'])
    if not fs: return [base for _ in lams]
    A,Bx=build(Ds,fs,'z',Dte); fin=[l for l in lams if np.isfinite(l)]
    Ps=ridge_fit_pred(A,Yt-a*Bt,Bx,fin) if fin else []
    it=iter(Ps); return [base if not np.isfinite(l) else base+next(it) for l in lams]
for fn,fs in [('L',[])]+[('L+'+s,[s]) for s in SINGLE]+[('L+inc[4,22,40]',['tap4','tap22','tap40']),('L+rh[x0,40,41,46]',['x0','tap40','B3^2','f46'])]:
  for k in range(1,KMAX+1):
    per={}
    for i,Dte in enumerate(data):
      tr=[D for j,D in enumerate(data) if j!=i]; lam=np.inf
      if fs and len(tr)>=2:
        err=np.zeros(len(LAMS2))
        for j,Dv in enumerate(tr):
          tr2=[D for jj,D in enumerate(tr) if jj!=j]; Ps=lpred(tr2,fs,Dv,k,LAMS2)
          err+=np.array([-cosr(P,Dv['Y'][k]).mean() for P in Ps])
        lam=LAMS2[err.argmin()]
      P=lpred(tr,fs,Dte,k,[lam])[0]; e=evalP(P,Dte['Y'][k],Dte['tid'][k]); e['lam']=float(lam) if np.isfinite(lam) else -1.0
      e['ranks']=e.pop('r').tolist(); per[Dte['tag']]=e
    res[f'L|{fn}|k{k}']=per
  print('L',fn,'%.0fs'%(time.time()-t0),flush=True)
# baselines: train-mean target; identity lens (state itself, unprobed) for k=1..4
base={}
for k in range(1,KMAX+1):
  per={}
  for i,Dte in enumerate(data):
    m=np.concatenate([D['Y'][k] for j,D in enumerate(data) if j!=i]).mean(0); P=np.tile(m,(len(Dte['ts']),1))
    e=evalP(P,Dte['Y'][k],Dte['tid'][k]); e.pop('r'); per[Dte['tag']]=e
  base[f'mean|k{k}']=per
  for s in SINGLE:
    per={}
    for Dte in data:
      X=Dte['X'][s]*(NW if s!='y' else 1); e=evalP(X,Dte['Y'][k],Dte['tid'][k]); e.pop('r'); per[Dte['tag']]=e
    base[f'lens|{s}|k{k}']=per
json.dump(dict(tags=[D['tag'] for D in data], n=[len(D['ts']) for D in data], ncand=int(len(cand)), ceiling=ceiling, res=res, base=base),open(out_path,'w'),indent=0)
print('done %.0fs'%(time.time()-t0))
