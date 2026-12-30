import json,numpy as np
J2=json.load(open('/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/docs/walk/loop-states/findings/tap_probes2.json')); J4=json.load(open('/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/docs/walk/loop-states/findings/tap_probes4.json')); tags=J2['tags']; rng=np.random.default_rng(2)
R={**J2['res'],**J4['res']}
def rr(key): return {t:1/(1+np.array(R[key][t]['ranks'])) for t in tags}
def cmp(a,b,k):
    A,B=rr(f'{a}|k{k}'),rr(f'{b}|k{k}'); d={t:A[t]-B[t] for t in tags}; P=np.concatenate([d[t] for t in tags])
    cb=np.array([np.concatenate([d[tags[i]] for i in rng.integers(0,6,6)]).mean() for _ in range(4000)])
    print('k%d %-18s %.3f vs %-8s %.3f  d %+.3f txt[%+.3f,%+.3f] %d/6'%(k,a,np.concatenate(list(A.values())).mean(),b,np.concatenate(list(B.values())).mean(),P.mean(),*np.percentile(cb,[2.5,97.5]),sum(d[t].mean()>0 for t in tags)))
for k in (2,3,4):
    for a in ['N|nx+tap40','N|nx+B3^2','N|nx+B3^1','N|nx+tap40+B3^2','N|nx+y']: cmp(a,'A|-',k)
    for a in ['N|nx+tap40','N|nx+B3^2','N|nx+y']: cmp(a,'N|nx',k)
