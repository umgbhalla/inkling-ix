# adversarial verifier 1: independent lens + dense ridge recompute for tap-probes claims
import sys, json, struct, numpy as np
RUNS='/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK='/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
VOCAB=200058
f=open(CK,'rb'); n=struct.unpack('<Q',f.read(8))[0]; H=json.loads(f.read(n)); base=8+n
def W(k):
    m=H[k]; a,b=m['data_offsets']; return np.memmap(CK,np.uint16,'r',base+a,(b-a)//2).reshape(m['shape'])
bf=lambda u:(np.asarray(u).astype(np.uint32)<<16).view(np.float32)
U=W('model.llm.unembed.weight'); NW=bf(W('model.llm.norm.weight'))
TAGS=['t1_prose64','t2_code64','t3_chat64','t4_num64','t5_rep64','t6_test16bos']
KEYS={'y':'y','tap40':'40.partial_out','B3^2':'41.partial_out','f46':'46.partial_out','tap4':'04.partial_out','x0':'00.partial_in','tap22':'22.partial_out','in41q':'41.in_q'}
D=[]
for t in TAGS:
    z=np.load(f'{RUNS}/{t}.npz'); toks=z['tokens'].astype(int); T=len(toks); ts=np.arange(1,T-4)
    D.append(dict(tag=t,toks=toks,ts=ts,X={k:z[v][ts].astype(np.float64) for k,v in KEYS.items()}))
allt=np.unique(np.concatenate([d['toks'] for d in D]))
rng=np.random.default_rng(12345)   # different seed from the lens author
cand=np.unique(np.concatenate([allt,rng.choice(VOCAB,16384,replace=False)]))
Uc=bf(U[cand]).astype(np.float64); Un=Uc/np.linalg.norm(Uc,axis=1,keepdims=True); ci={int(t):i for i,t in enumerate(cand)}
for d in D:
    d['tid']={k:np.array([ci[int(d['toks'][t+k])] for t in d['ts']]) for k in (1,2,3)}
def ranks(P,tid):
    C=(P/np.linalg.norm(P,axis=1,keepdims=True))@Un.T; tc=C[np.arange(len(P)),tid]; return (C>tc[:,None]).sum(1)
out={'ncand':len(cand),'n':[len(d['ts']) for d in D]}
# 1) lens, mean over texts, with and without the norm weight, k=1,2
for k in (1,2):
    for s in ['y','f46','tap40','B3^2','tap4','x0','tap22']:
        for mode in ('nw','raw'):
            per=[float((1/(ranks(d['X'][s]*(NW if mode=='nw' else 1),d['tid'][k])+1)).mean()) for d in D]
            out[f'lens|{s}|{mode}|k{k}']=dict(mean=round(float(np.mean(per)),3),pooled=None,per=[round(x,3) for x in per])
# 2) dense dual ridge, z-score per dim, lambda by nested LOTO on MRR (own implementation)
LAMS=np.logspace(-2,3,11)
def zs(tr,te):
    mu=tr.mean(0); sd=tr.std(0)+1e-6; a=(tr-mu)/sd; b=(te-mu)/sd; sc=np.sqrt((a**2).sum(1).mean()); return a/sc,b/sc
def fitpred(a,Y,b,lams):
    K=a@a.T; s,V=np.linalg.eigh(K); m=Y.mean(0); VtY=V.T@(Y-m); Kt=b@a.T; md=np.trace(K)/len(K)
    return [m+Kt@(V@(VtY/(s+l*md)[:,None])) for l in lams]
def feats(ds,fs,dte):
    A=[];B=[]
    for s in fs:
        a,b=zs(np.concatenate([d['X'][s] for d in ds]),dte['X'][s]); A.append(a);B.append(b)
    return np.concatenate(A,1),np.concatenate(B,1)
def Yof(ds,k): return np.concatenate([Un[d['tid'][k]] for d in ds])
def run(fs,k):
    rr=[]
    for i,te in enumerate(D):
        tr=[d for j,d in enumerate(D) if j!=i]
        sc=np.zeros(len(LAMS))
        for j,dv in enumerate(tr):
            tr2=[d for jj,d in enumerate(tr) if jj!=j]; a,b=feats(tr2,fs,dv)
            for li,P in enumerate(fitpred(a,Yof(tr2,k),b,LAMS)): sc[li]+=(1/(ranks(P,dv['tid'][k])+1)).sum()
        lam=LAMS[sc.argmax()]; a,b=feats(tr,fs,te); P=fitpred(a,Yof(tr,k),b,[lam])[0]
        rr.append(1/(ranks(P,te['tid'][k])+1))
    return rr
def boot(ra,rb,B=2000):
    g=np.random.default_rng(0); idx=np.arange(len(ra)); out=[]
    for _ in range(B):
        s=g.choice(idx,len(idx)); a=np.concatenate([ra[i] for i in s]); b=np.concatenate([rb[i] for i in s]); out.append(a.mean()-b.mean())
    return [round(float(np.percentile(out,2.5)),3),round(float(np.percentile(out,97.5)),3)]
res={}
for k in (1,2):
    for s in ['y','tap40','B3^2','f46','in41q']:
        res[(s,k)]=run([s],k); out[f'dense|{s}|k{k}']=dict(pooled=round(float(np.concatenate(res[(s,k)]).mean()),3),per=[round(float(r.mean()),3) for r in res[(s,k)]])
for k in (1,2):
    for s in ['tap40','B3^2','f46','in41q']:
        a=res[(s,k)]; b=res[('y',k)]
        out[f'delta|{s}-y|k{k}']=dict(d=round(float(np.concatenate(a).mean()-np.concatenate(b).mean()),3),ci=boot(a,b),wins=int(sum(x.mean()>y.mean() for x,y in zip(a,b))),
            d_no_t5=round(float(np.concatenate([a[i] for i in (0,1,2,3,5)]).mean()-np.concatenate([b[i] for i in (0,1,2,3,5)]).mean()),3))
print(json.dumps(out,indent=0))
