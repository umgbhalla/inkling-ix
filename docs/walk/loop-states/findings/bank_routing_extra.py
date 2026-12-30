"""Second-order checks for bank routing: (1) PC1 routing factor vs surprisal and next-token entropy from the traced y,
(2) content vs function words, (3) repeated span in t5: is routing set by token identity or by context.
usage: bank_routing_extra.py IN.npz"""
import sys
sys.path.insert(0, '/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref')
import numpy as np
from ixref.formats import Weights, widen_bf16
np.set_printoptions(precision=3, suppress=True, linewidth=200)
RUNS = '/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
w = Weights('/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors')
U = w.raw('model.llm.unembed.weight'); V = 200058
Z = np.load(sys.argv[1]); tags = sorted({k.split('|')[0] for k in Z.keys()})
get = lambda t, k: Z[f'{t}|{k}']
FUNC = set('the a an of to in on for and or but is was were be by at as with that this it its from after before into than then so if not are has had have'.split())
def head(y):
    L = np.empty((len(y), V), np.float32)
    for s in range(0, V, 20000):
        e = min(V, s + 20000); L[:, s:e] = 30 * np.tanh(y @ widen_bf16(U[s:e]).T / 30)
    L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True); return P
rows = []
for t in tags:
    tr = np.load(f'{RUNS}/{t}.npz'); y = tr['y'].astype(np.float32); toks = get(t, 'toks'); T = len(toks)
    P = head(y)
    sur = np.full(T, np.nan); sur[1:] = -np.log(P[np.arange(T - 1), toks[1:]] + 1e-30)   # surprise of token t given < t
    ent = -(P * np.log(P + 1e-30)).sum(1)                                                 # entropy of prediction made at t
    rows.append((t, sur, ent))
    print(t, 'median surprisal %.2f nats, median entropy %.2f' % (np.nanmedian(sur), np.median(ent)))
# pooled features (pos>0)
LD = np.concatenate([get(t, 'LD')[..., 1:] for t in tags], -1); Wt = np.concatenate([get(t, 'W')[..., 1:] for t in tags], -1)
C = np.concatenate([get(t, 'cls')[1:] for t in tags]); S = np.concatenate([get(t, 'strs')[1:] for t in tags]); TX = np.concatenate([[t] * (len(get(t, 'cls')) - 1) for t in tags])
SUR = np.concatenate([r[1][1:] for r in rows]); ENT = np.concatenate([r[2][1:] for r in rows])
N = LD.shape[-1]; F = LD.reshape(96, N).T; Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
u, s, vt = np.linalg.svd(Fz, full_matrices=False); pc1 = u[:, 0] * s[0]
pc1 *= np.sign(np.corrcoef(pc1, F.mean(1))[0, 1])
W2 = LD.reshape(96, N)[:48].mean(0); W3 = LD.reshape(96, N)[48:].mean(0)
sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
print('\nN', N, 'Spearman PC1 (B2-leaning +) vs surprisal %.3f, vs entropy %.3f' % (sp(pc1, SUR), sp(pc1, ENT)))
for t in tags:
    m = TX == t; print('  within %s: rho(PC1,sur) %.3f rho(PC1,ent) %.3f' % (t, sp(pc1[m], SUR[m]), sp(pc1[m], ENT[m])))
print('Spearman per (pass,layer,stream) w_B2 vs surprisal (rows L6..17, cols attn k v mlp)')
R = np.array([[sp(Wt[p, j, si], SUR) for si in range(4)] for p in range(2) for j in range(12)]).reshape(2, 12, 4)
print('p1\n', R[0], '\np2\n', R[1])
iscont = np.array([c == 'word' and s.strip().lower() not in FUNC for c, s in zip(C, S)])
isfunc = np.array([c == 'word' and s.strip().lower() in FUNC for c, s in zip(C, S)])
print('\ncontent words n=%d, function words n=%d' % (iscont.sum(), isfunc.sum()))
print('PC1 mean: content %.2f function %.2f punct %.2f space %.2f digit %.2f code %.2f special %.2f' % tuple(pc1[m].mean() for m in (iscont, isfunc, C == 'punct', C == 'space', C == 'digit', C == 'code', C == 'special')))
print('median surprisal: content %.2f function %.2f punct %.2f digit %.2f code %.2f space %.2f' % tuple(np.nanmedian(SUR[m]) for m in (iscont, isfunc, C == 'punct', C == 'digit', C == 'code', C == 'space')))
for p, l, si, nm in ((0, 9, 2, 'p1 L9 v'), (1, 9, 2, 'p2 L9 v'), (0, 8, 2, 'p1 L8 v'), (1, 8, 1, 'p2 L8 k'), (0, 15, 2, 'p1 L15 v'), (1, 15, 2, 'p2 L15 v'), (0, 11, 1, 'p1 L11 k')):
    x = Wt[p, l - 6, si]; print('  %-9s w_B2 content %.3f function %.3f' % (nm, x[iscont].mean(), x[isfunc].mean()))
# partial out class: does surprisal still predict PC1 inside the word class?
m = iscont | isfunc
print('rho(PC1,sur) inside words %.3f; inside content %.3f' % (sp(pc1[m], SUR[m]), sp(pc1[iscont], SUR[iscont])))
# repeated span in t5
if 't5_rep64' in tags:
    toks = list(get('t5_rep64', 'toks')); T = len(toks); L5 = get('t5_rep64', 'LD').reshape(96, T); W5 = get('t5_rep64', 'W')
    best = (0, 0, 0)
    for i in range(1, T):
        for j in range(i + 1, T):
            k = 0
            while j + k < T and toks[i + k] == toks[j + k] and i + k < j: k += 1
            if k > best[2]: best = (i, j, k)
    i, j, k = best; strs = get('t5_rep64', 'strs')
    print('\nT5 repeat: first copy at %d, second at %d, length %d: %r' % (i, j, k, ''.join(strs[i:i + k])))
    a = L5[:, i:i + k]; b = L5[:, j:j + k]
    sur5 = rows[tags.index('t5_rep64')][1]
    print('surprisal median copy1 %.2f copy2 %.2f' % (np.nanmedian(sur5[i:i + k]), np.nanmedian(sur5[j:j + k])))
    print('w_B2 mean copy1 vs copy2, pooled over 96 routes: %.3f vs %.3f' % (W5[..., i:i + k].mean(), W5[..., j:j + k].mean()))
    print('per-route corr across aligned tokens (copy1 vs copy2), median over 96 routes: %.3f' % np.median([np.corrcoef(a[r], b[r])[0, 1] for r in range(96)]))
    d = (b - a); print('mean shift of logit-diff copy2-copy1 (positive = more B2), median over routes %.3f; frac routes shifting to B3 %.2f' % (np.median(d.mean(1)), (d.mean(1) < 0).mean()))
    print('route-wise shift p1 (L x attn,k,v,mlp)\n', d.mean(1).reshape(2, 12, 4)[0].round(2), '\np2\n', d.mean(1).reshape(2, 12, 4)[1].round(2))
    pcA = pc1[TX == 't5_rep64']
    print('PC1 copy1 mean %.2f copy2 mean %.2f' % (pcA[i - 1:i - 1 + k].mean(), pcA[j - 1:j - 1 + k].mean()))
