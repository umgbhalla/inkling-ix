# tap-probes round 3 (H4): fixed lens+correction family (no intercept shift on the lambda=inf branch) and per-dimension (diagonal) probes.
# round-2 header kept below for the shared parts.
# tap-probes round 2 (H4): MRR-selected ridge probes with per-position ranks for paired tests.
# Families:  P|S  ridge(S) alone;  A|S  ridge([y, nx, S]) where nx = normed embedding of the true next token (the drafter's anchor);
#            A|-  ridge([y, nx]) baseline;  L|S  zero-shot y-lens + ridge correction from S (lambda grid includes inf = no correction).
# lambda chosen by nested leave-one-text-out on MRR over a small candidate set (corpus tokens + 2048 random); outer eval on corpus + 16384 random.
# usage: python -I tap_probes2.py OUT.json tag1 tag2 ...
import sys, json, struct, time, numpy as np
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
VOCAB=200058; KMAX=4
LAMS=list(np.logspace(-2,3,11))
out_path, tags = sys.argv[1], sys.argv[2:]
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def wmap(k):
    m=H[k]; a,b=m['data_offsets']; return np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
bf=lambda u: (np.asarray(u).astype(np.uint32)<<16).view(np.float32).astype(np.float64)
U=wmap('model.llm.unembed.weight')
STATE_KEYS={'x0':'00.partial_in','tap4':'04.partial_out','B1':'05.partial_out','tap22':'22.partial_out','B2^0':'11.partial_out','B2^1':'23.partial_out',
 'B2^2':'35.partial_out','B3^0':'17.partial_out','B3^1':'29.partial_out','tap40':'40.partial_out','B3^2':'41.partial_out','f46':'46.partial_out','B4':'47.partial_out','y':'y'}
SING=list(STATE_KEYS)
texts=[]
for tg in tags:
    d=np.load(f'{RUNS}/{tg}.npz'); toks=d['tokens'].astype(np.int64); T=len(toks); ts=np.arange(1,T-KMAX)
    S={k:d[v].astype(np.float64) for k,v in STATE_KEYS.items()}
    X={k:S[k][ts] for k in SING}; X['nx']=S['x0'][ts+1]
    texts.append(dict(tag=tg,toks=toks,ts=ts,X=X))
allt=np.unique(np.concatenate([D['toks'] for D in texts]))
rng=np.random.default_rng(0); r16=rng.choice(VOCAB,16384,replace=False)
cand=np.unique(np.concatenate([allt,r16])); small=np.unique(np.concatenate([allt,r16[:2048]]))
Uc=bf(U[cand]); Ucn=Uc/np.linalg.norm(Uc,axis=1,keepdims=True); ci={int(t):i for i,t in enumerate(cand)}
sm_idx=np.array([ci[int(t)] for t in small]); Usm=Ucn[sm_idx]; si={int(t):i for i,t in enumerate(small)}
for D in texts:
    D['Y']={k:Ucn[[ci[int(D['toks'][t+k])] for t in D['ts']]] for k in range(1,KMAX+1)}
    D['tid']={k:np.array([ci[int(D['toks'][t+k])] for t in D['ts']]) for k in range(1,KMAX+1)}
    D['sid']={k:np.array([si[int(D['toks'][t+k])] for t in D['ts']]) for k in range(1,KMAX+1)}
ul=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
def build(Ds,fs,Dte):
    A=[];B=[]
    for s in fs:
        Xtr=np.concatenate([D['X'][s] for D in Ds]); mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6*Xtr.std()
        a=(Xtr-mu)/sd; b=(Dte['X'][s]-mu)/sd; sc=np.sqrt((a**2).sum(1).mean()); A.append(a/sc); B.append(b/sc)
    return np.concatenate(A,1),np.concatenate(B,1)
def fit(Ds,fs,Dte,k,lens):
    """returns (base_te, KteV, s, md, VtR): pred(l) = base + mean + (KteV/(s+l*md)) @ VtR"""
    Yt=np.concatenate([D['Y'][k] for D in Ds])
    if lens:
        Bt=np.concatenate([ul(D['X']['y']) for D in Ds]); a=(Bt*Yt).sum()/(Bt*Bt).sum(); Rt=Yt-a*Bt; base=a*ul(Dte['X']['y'])
    else: Rt=Yt; base=np.zeros((len(Dte['ts']),Yt.shape[1]))
    if not fs: return base,None
    A,B=build(Ds,fs,Dte); K=A@A.T; s,V=np.linalg.eigh(K); m=Rt.mean(0)
    return base, (B@A.T@V, s, np.trace(K)/len(K), V.T@(Rt-m), m)
def preds(F,lams):
    base,rest=F
    if rest is None: return [base for _ in lams]
    KV,s,md,VtR,m=rest
    return [base if not np.isfinite(l) else base+m+(KV/(s+l*md))@VtR for l in lams]
def ranks(P,Ucands,tid):
    C=ul(P)@Ucands.T; tc=C[np.arange(len(P)),tid]; return (C>tc[:,None]).sum(1)
def run(fs,lens,k,with_inf):
    lams=LAMS+([np.inf] if with_inf else [])
    out={}; 
    for i,Dte in enumerate(texts):
        tr=[D for j,D in enumerate(texts) if j!=i]
        if fs:
            sc=np.zeros(len(lams))
            for j,Dv in enumerate(tr):
                tr2=[D for jj,D in enumerate(tr) if jj!=j]
                for li,P in enumerate(preds(fit(tr2,fs,Dv,k,lens),lams)): sc[li]+=(1/(1+ranks(P,Usm,Dv['sid'][k]))).mean()
            lam=lams[int(sc.argmax())]
        else: lam=np.inf
        P=preds(fit(tr,fs,Dte,k,lens),[lam])[0]
        if not fs and not lens: P=P+np.concatenate([D['Y'][k] for D in tr]).mean(0)   # train-mean predictor
        r=ranks(P,Ucn,Dte['tid'][k]); out[Dte['tag']]=dict(lam=float(lam) if np.isfinite(lam) else -1.0, ranks=r.tolist())
    return out
# diagonal probe: P = sum_s diag(w_s) S_s (raw states, norm weight not applied; per-dim joint ridge over the parts, no intercept).
# 2304 x |parts| parameters, so it cannot memorise token identities and transfers to tokens unseen in training.
def dfit(Ds,fs,Dte,k):
    Yt=np.concatenate([D['Y'][k] for D in Ds]); Xs=[np.concatenate([D['X'][s] for D in Ds]) for s in fs]
    sc=[np.sqrt((x**2).mean()) for x in Xs]; Xs=[x/c for x,c in zip(Xs,sc)]; Xe=np.stack([Dte['X'][s]/c for s,c in zip(fs,sc)],-1)
    X=np.stack(Xs,-1)                     # N,H,p
    G=np.einsum('nhp,nhq->hpq',X,X); b=np.einsum('nhp,nh->hp',X,Yt); N=len(Yt)
    return G,b,Xe,N
def dpred(F,lams):
    G,b,Xe,N=F; p=G.shape[1]; out=[]
    for l in lams:
        w=np.linalg.solve(G+l*N*np.eye(p)[None],b[...,None])[...,0]   # H,p
        out.append(np.einsum('nhp,hp->nh',Xe,w))
    return out
DLAMS=[0.0,1e-3,1e-2,1e-1,1.0]
def drun(fs,k):
    out={}
    for i,Dte in enumerate(texts):
        tr=[D for j,D in enumerate(texts) if j!=i]; sc=np.zeros(len(DLAMS))
        for j,Dv in enumerate(tr):
            tr2=[D for jj,D in enumerate(tr) if jj!=j]
            for li,P in enumerate(dpred(dfit(tr2,fs,Dv,k),DLAMS)): sc[li]+=(1/(1+ranks(P,Usm,Dv['sid'][k]))).mean()
        lam=DLAMS[int(sc.argmax())]; P=dpred(dfit(tr,fs,Dte,k),[lam])[0]
        out[Dte['tag']]=dict(lam=lam, ranks=ranks(P,Ucn,Dte['tid'][k]).tolist())
    return out
FAM={'L|-':([],True,True)}
for s in ['x0','tap4','tap22','tap40','B3^2','f46','B4','y']: FAM[f'L|{s}']=([s],True,True)
FAM['L|inc[4,22,40]']=(['tap4','tap22','tap40'],True,True)
FAM['L|rh[x0,40,41,46]']=(['x0','tap40','B3^2','f46'],True,True)
res={}; t0=time.time()
for name,(fs,lens,winf) in FAM.items():
    for k in (1,2): res[f'{name}|k{k}']=run(fs,lens,k,winf)
    print(name,'%.0fs'%(time.time()-t0),flush=True)
DF={f'D|{s}':[s] for s in SING}
for s in SING:
    if s!='y': DF[f'Dy|{s}']=['y',s]
DF['Dy|-']=['y']; DF['Dyn|-']=['y','nx']
for s in ['x0','tap4','B1','tap22','B2^1','B2^2','B3^1','tap40','B3^2','f46','B4']: DF[f'Dyn|{s}']=['y','nx',s]
DF['Dyn|inc[4,22,40]']=['y','nx','tap4','tap22','tap40']; DF['Dyn|rh[x0,40,41,46]']=['y','nx','x0','tap40','B3^2','f46']
DF['Dy|inc[4,22,40]']=['y','tap4','tap22','tap40']; DF['Dy|rh[x0,40,41,46]']=['y','x0','tap40','B3^2','f46']; DF['D|nx']=['nx']
for name,fs in DF.items():
    for k in range(1,KMAX+1): res[f'{name}|k{k}']=drun(fs,k)
    print(name,'%.0fs'%(time.time()-t0),flush=True)
toks={D['tag']:[int(D['toks'][t]) for t in D['ts']] for D in texts}
json.dump(dict(tags=tags,n=[len(D['ts']) for D in texts],ncand=int(len(cand)),nsmall=int(len(small)),res=res,toks_at_t=toks),open(out_path,'w'))
print('done %.0fs'%(time.time()-t0))
