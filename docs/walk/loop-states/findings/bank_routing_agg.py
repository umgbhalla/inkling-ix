"""Aggregate bank_routing.py output: per (pass, layer, stream) mean weight on B2 by token class,
eta^2 of class on the logit difference, permutation tests for H3, routing factor structure, controller keep/gain.
usage: bank_routing_agg.py IN.npz"""
import sys
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
Z = np.load(sys.argv[1])
tags = sorted({k.split('|')[0] for k in Z.keys()})
S = ['attn', 'k', 'v', 'mlp']
get = lambda t, k: Z[f'{t}|{k}']
rng = np.random.default_rng(0)
# pool tokens over texts, drop position 0 (bos/sink) everywhere
W = []; LD = []; KE = []; GA = []; GM = []; RA = []; CM = []; MA = []; C = []; TX = []; ST = []
for t in tags:
    keep = np.arange(len(get(t, 'cls'))) > 0
    W.append(get(t, 'W')[..., keep]); LD.append(get(t, 'LD')[..., keep]); KE.append(get(t, 'KEEP')[..., keep])
    GA.append(get(t, 'GAIN')[..., keep]); GM.append(get(t, 'GM')[..., keep]); RA.append(get(t, 'RAT')[..., keep]); CM.append(get(t, 'CM')[..., keep])
    MA.append(get(t, 'MASS')[..., keep])
    C += list(get(t, 'cls')[keep]); TX += [t] * keep.sum(); ST += list(get(t, 'strs')[keep])
    print('text', t, 'T', len(keep), 'ctrl recompute max err', get(t, 'err').max())
cat = lambda L: np.concatenate(L, -1)
W, LD, KE, GA, GM, RA, CM, MA = map(cat, (W, LD, KE, GA, GM, RA, CM, MA))
C = np.array(C); TX = np.array(TX); ST = np.array(ST); N = len(C)
classes = [c for c in ['word', 'punct', 'digit', 'code', 'space', 'special', 'mixed'] if (C == c).sum() >= 3]
print('N tokens (pos>0)', N, {c: int((C == c).sum()) for c in classes})

def eta2(x, lab):
    mu = x.mean(); ss = ((x - mu) ** 2).sum()
    return sum(((x[lab == c] - x[lab == c].mean()) ** 0 * (x[lab == c].mean() - mu) ** 2).sum() for c in set(lab)) / ss

print('\n== A. weight on B2 (rest on B3), mean over tokens by class; eta2 = share of logit-diff variance explained by class; etaT by text ==')
print('p  L  stream  all   ' + ' '.join('%7s' % c for c in classes) + '   eta2c  eta2text  sd(all)')
for p in range(2):
    for j in range(12):
        for si, s in enumerate(S):
            x = W[p, j, si]; ld = LD[p, j, si]
            lab = C.copy(); m = np.isin(lab, classes)
            e = eta2(ld[m], lab[m]); et = eta2(ld, TX)
            print('p%d L%02d %-5s %.3f  ' % (p + 1, 6 + j, s, x.mean()) + ' '.join('%7.3f' % x[C == c].mean() for c in classes) + '   %.3f  %.3f  %.3f' % (e, et, x.std()))

def perm(a, b, n=2000):
    d = a.mean() - b.mean(); ab = np.concatenate([a, b]); k = len(a); c = 0
    for _ in range(n):
        rng.shuffle(ab); c += abs(ab[:k].mean() - ab[k:].mean()) >= abs(d)
    return d, (c + 1) / (n + 1)
print('\n== B. H3 test: k/v at L8,L9,L14,L15: w_B2(class) - w_B2(word), permutation p (2000) ==')
for p in range(2):
    for l in (8, 9, 14, 15):
        for si in (1, 2):
            x = W[p, l - 6, si]; row = []
            for c in ('digit', 'code', 'punct', 'special'):
                if (C == c).sum() >= 3:
                    d, pv = perm(x[C == c], x[C == 'word']); row.append('%s %+.3f (p=%.3f)' % (c, d, pv))
            print('p%d L%02d %s' % (p + 1, l, S[si]), ' | '.join(row))
print('\n== B2. same test restricted to within-text (code text t2 / num text t4 vs word tokens of same text) ==')
for t in tags:
    mt = TX == t
    for p in range(2):
        row = []
        for l in (8, 9, 14, 15):
            for si in (1, 2):
                x = W[p, l - 6, si]
                for c in ('digit', 'code'):
                    a = x[mt & (C == c)]; b = x[mt & (C == 'word')]
                    if len(a) >= 3 and len(b) >= 3: row.append('L%d%s %s %+.2f' % (l, S[si], c, a.mean() - b.mean()))
        if row: print(t, 'p%d' % (p + 1), ' '.join(row))

print('\n== C. Per-text mean w_B2 for key routes ==')
for p in range(2):
    for l, si in ((8, 1), (8, 2), (9, 1), (9, 2), (14, 2), (15, 2), (6, 0), (6, 3), (11, 0)):
        print('p%d L%02d %-4s' % (p + 1, l, S[si]), ' '.join('%s %.3f' % (t, W[p, l - 6, si][TX == t].mean()) for t in tags))

print('\n== D. Routing factor structure: PCA over tokens of the 96 logit-diff features (z-scored) ==')
F = LD.reshape(96, N).T; Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)
u, s, vt = np.linalg.svd(Fz, full_matrices=False); ev = s ** 2 / (s ** 2).sum()
print('explained', ev[:6].round(3), 'PR', (ev.sum() ** 2 / (ev ** 2).sum()).round(2))
pc1 = u[:, 0] * s[0]
sign = np.sign(np.corrcoef(pc1, LD.reshape(96, N).mean(0))[0, 1]); pc1 *= sign
print('PC1 mean by class', {c: round(float(pc1[C == c].mean()), 2) for c in classes})
print('PC1 mean by text', {t: round(float(pc1[TX == t].mean()), 2) for t in tags})
order = np.argsort(pc1)
print('PC1 most B3-leaning tokens', [(TX[i][:2], ST[i]) for i in order[:12]])
print('PC1 most B2-leaning tokens', [(TX[i][:2], ST[i]) for i in order[-12:]])
lo = vt[0].reshape(2, 12, 4) * sign
print('PC1 loadings p1 [L x attn,k,v,mlp]\n', lo[0].round(2), '\np2\n', lo[1].round(2))
print('mean pairwise corr of logit-diff across streams of same (p,L):',
      np.mean([np.corrcoef(LD[p, j])[np.triu_indices(4, 1)].mean() for p in range(2) for j in range(12)]).round(3))
print('corr p1 vs p2 of same (L,stream):', np.array([[np.corrcoef(LD[0, j, si], LD[1, j, si])[0, 1] for si in range(4)] for j in range(12)]).round(2))

print('\n== E. Massive dims (2027,2230,378,1943) share of the logit difference: median |part|/|ld| and corr(part, ld) ==')
for p in range(2):
    rows = []
    for j in range(12):
        rows.append(' '.join('%.2f/%.2f' % (np.median(np.abs(MA[p, j, si]) / (np.abs(LD[p, j, si]) + 1e-9)), np.corrcoef(MA[p, j, si], LD[p, j, si])[0, 1]) for si in range(4)))
    for j, r in enumerate(rows): print('p%d L%02d' % (p + 1, 6 + j), r)

print('\n== F. Controller: mean keep (1-tanh F), mean gain, mean|gain|, |gain*m|/|keep*d|, cos(out,d); median over tokens ==')
for p in range(2):
    for j in range(12):
        print('p%d L%02d ' % (p + 1, 6 + j) + ' | '.join('%s k%.3f g%+.3f |g|%.3f r%.3f c%.3f' % (s, np.median(KE[p, j, si]), np.median(GA[p, j, si]), np.median(GM[p, j, si]), np.median(RA[p, j, si]), np.median(CM[p, j, si])) for si, s in enumerate(S)))
print('\n== F2. message/self ratio r by class (mean over layers), per stream and pass ==')
for p in range(2):
    for si, s in enumerate(S):
        print('p%d %-4s' % (p + 1, s), ' '.join('%s %.3f' % (c, RA[p, :, si][:, C == c].mean()) for c in classes))
print('\n== F3. corr over tokens between w_B2 and ratio r (does a B2 pull come with a stronger message?) ==')
print(np.array([[np.corrcoef(W[p, j, si], RA[p, j, si])[0, 1] for si in range(4)] for p in range(2) for j in range(12)]).reshape(2, 12, 4).round(2))
