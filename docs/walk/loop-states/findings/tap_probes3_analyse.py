# analyse tap_probes2.json: pooled MRR / top1 / top5 / median log-rank per family and k, paired deltas with bootstrap CIs
import sys, json, numpy as np
J=json.load(open(sys.argv[1])); tags=J['tags']; R=J['res']; rng=np.random.default_rng(1)
def arr(key): return {t:np.array(R[key][t]['ranks']) for t in tags}
def stats(rk):
    r=np.concatenate([rk[t] for t in tags]); return dict(mrr=(1/(1+r)).mean(), top1=(r==0).mean(), top5=(r<5).mean(), med=np.median(r))
def boot(a,b,B=4000):
    """paired delta of MRR (a-b); CI by (i) position bootstrap pooled, (ii) text-cluster bootstrap; also texts improved"""
    da={t:1/(1+a[t])-1/(1+b[t]) for t in tags}; pooled=np.concatenate([da[t] for t in tags]); d=pooled.mean()
    pb=np.array([pooled[rng.integers(0,len(pooled),len(pooled))].mean() for _ in range(B)])
    cb=[]
    for _ in range(B):
        ss=rng.integers(0,len(tags),len(tags)); cb.append(np.concatenate([da[tags[i]] for i in ss]).mean())
    cb=np.array(cb); wins=sum(da[t].mean()>0 for t in tags)
    return d, np.percentile(pb,[2.5,97.5]), np.percentile(cb,[2.5,97.5]), wins
fams=sorted({k.rsplit('|',1)[0] for k in R})
print('texts',tags,'n',J['n'],'cands',J['ncand'])
for k in (1,2,3,4):
    print(f'\n== k={k}: pooled over {sum(J["n"])} positions')
    rows=[]
    for f in fams:
        key=f'{f}|k{k}'
        if key not in R: continue
        s=stats(arr(key)); rows.append((f,s))
    for f,s in rows: print('%-22s mrr %.3f top1 %.3f top5 %.3f medrank %6.0f'%(f,s['mrr'],s['top1'],s['top5'],s['med']))
print('\n== paired deltas (MRR) with 95% CI: position-bootstrap | text-cluster bootstrap | texts improved of 6')
def cmp(a,b,k):
    if f'{a}|k{k}' not in R or f'{b}|k{k}' not in R: return
    d,pc,cc,w=boot(arr(f'{a}|k{k}'),arr(f'{b}|k{k}'))
    print('k%d %-20s vs %-10s %+.3f  pos[%+.3f,%+.3f] txt[%+.3f,%+.3f] %d/6'%(k,a,b,d,pc[0],pc[1],cc[0],cc[1],w))
SS=['x0','tap4','B1','tap22','B2^0','B2^1','B2^2','B3^0','B3^1','tap40','B3^2','f46','B4','inc[4,22,40]','rh[x0,40,41,46]']
for k in (1,2,3,4):
    for s in SS: cmp('Dy|'+s,'Dy|-',k)
    cmp('Dyn|-','Dy|-',k)
    for s in SS: cmp('Dyn|'+s,'Dyn|-',k)
    for s in ['tap40','B3^2','f46','B4','x0','tap4','tap22']: cmp('D|'+s,'D|y',k)
for k in (1,2):
    for s in ['x0','tap4','tap22','tap40','B3^2','f46','B4','y','inc[4,22,40]','rh[x0,40,41,46]']: cmp('L|'+s,'L|-',k)
print('\n== lambdas chosen (D/Dy, k=1,2)')
for f in ['D|y','Dy|tap40','Dyn|-','Dyn|tap40']:
  for k in (1,2): print(f,k,[R[f'{f}|k{k}'][t]['lam'] for t in tags])
print('\n== L family: fraction of folds where lambda=inf (no correction) was chosen')
for f in fams:
    if f.startswith('L|'):
        for k in (1,2): print(f,k,np.mean([R[f'{f}|k{k}'][t]['lam']<0 for t in tags]))
# t5 repeated span: positions in second copy vs first
T5='t5_rep64'
if T5 in tags:
    n=len(R['D|y|k2'][T5]['ranks']); toks=J['toks_at_t'][T5]
    # second copy: positions whose (token, next token) bigram appeared earlier
    seen=set(); second=[]
    for i in range(n):
        bg=(toks[i], toks[i+1] if i+1<n else -1); second.append(bg in seen); seen.add(bg)
    second=np.array(second)
    print('\n== t5 copy span: n second-copy positions',second.sum(),'of',n)
    for f in ['D|y','Dy|-','Dyn|-','Dyn|tap40','Dyn|B3^2','Dyn|x0','Dyn|tap4','Dyn|inc[4,22,40]','Dyn|rh[x0,40,41,46]','L|-','L|tap40']:
        line=[]
        for k in (1,2,3,4):
            key=f'{f}|k{k}'
            if key not in R: continue
            r=np.array(R[key][T5]['ranks']); line.append('k%d first %.3f second %.3f'%(k,(1/(1+r[~second])).mean(),(1/(1+r[second])).mean()))
        print('%-20s'%f,' | '.join(line))
