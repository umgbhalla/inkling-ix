#!/usr/bin/env python3
"""Check D-SAMPLE distribution-test picks: path equality, chi-square vs exact f64 probabilities.
usage: dist_check.py DATA_DIR T NSEEDS [pilot]
pilot: gate path identity and accounting only; report insufficient power instead of statistical pass.
"""
import glob, math, pathlib, sys
import numpy as np

data = pathlib.Path(sys.argv[1]); T = float(sys.argv[2]); N = int(sys.argv[3])
pilot = len(sys.argv) > 4 and sys.argv[4] == 'pilot'
def chunks(prefix):
    rows = []
    for p in data.glob(prefix + '_*.bin'):
        tail = p.stem.rsplit('_', 2)
        try:
            st, ct = int(tail[-2]), int(tail[-1])
        except ValueError:
            continue
        if p.name.startswith(prefix + '_T' + ('%g' % T) + '_'):
            rows.append((st, p))
    rows.sort()
    return rows

def load(prefix, width):
    out = np.zeros((N, width), dtype='<u4')
    seen = np.zeros(N, dtype=np.int32)
    rows = chunks(prefix)
    expect = 0
    for st, p in rows:
        a = np.fromfile(p, dtype='<u4')
        assert a.size % width == 0, (p, a.size, width)
        a = a.reshape(-1, width)
        ct = len(a)
        if st != expect:
            raise SystemExit(f'{prefix}: seed interval gap/overlap at {st}, expected {expect}')
        if st + ct > N: raise SystemExit(f'{prefix}: exceeds N at {p}')
        out[st:st+ct] = a
        seen[st:st+ct] += 1
        expect += ct
    if expect != N or not np.all(seen == 1):
        raise SystemExit(f'{prefix}: coverage expect={expect} N={N} bad={np.where(seen != 1)[0][:5]}')
    return out

single = load('singlepos', 8)
fb = load('fallback', 1)[:, 0]
am = load('argmax', 1)[:, 0]
print('path equality:')
ok = True
for Nw in (2, 3, 4, 8):
    w = load(f'wide{Nw}', Nw)
    for t in range(Nw):
        mis = int(np.sum(w[:, t] != single[:, t]))
        if mis: print(f'  wide{Nw} slot {t}: {mis} mismatches vs single pos {t}'); ok = False
print('  single pos0 vs fallback:', int(np.sum(fb != single[:, 0])), 'mismatches')
print('  single pos0 vs argmax_part_final:', int(np.sum(am != single[:, 0])), 'mismatches')
if np.any(fb != single[:, 0]) or np.any(am != single[:, 0]): ok = False
if not ok: raise SystemExit('PATH EQUALITY FAIL')

# Exact probabilities from the same raw logits in f64.
logits = np.fromfile(data / 'logits.f32', dtype='<f4', count=200058).astype(np.float64)
c = 30.0 * np.tanh(logits / 30.0)
s = c / T
s -= s.max()
p = np.exp(s); p /= p.sum()
counts = np.bincount(single[:, 0].astype(np.int64), minlength=len(p))
# top-63 rows + tail; merge any bucket expected < 5 into the tail bucket
order = np.argsort(-p)
kept_top = []
for i in order[:63]:
    e = N * p[i]
    if e >= 5.0: kept_top.append(int(i))
tail_mask = np.ones(len(p), dtype=bool)
tail_mask[kept_top] = False
O = np.array([counts[i] for i in kept_top] + [int(counts[tail_mask].sum())], dtype=np.float64)
E = np.array([N * p[i] for i in kept_top] + [float(N * p[tail_mask].sum())], dtype=np.float64)
if abs(O.sum() - N) > 1e-6:
    raise SystemExit(f'count mass mismatch sum(O)={O.sum()} N={N}')
if abs(E.sum() - N) > 1e-6:
    raise SystemExit(f'expected mass mismatch sum(E)={E.sum()} N={N}')
chi2 = float(np.sum((O - E) ** 2 / E)); df = len(O) - 1

def gammaincc(a, x):
    if x < 0 or a <= 0: return float('nan')
    if x == 0: return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        # series for P(a,x)
        ap = a; summ = 1.0 / a; delta = summ
        for _ in range(10000):
            ap += 1.0; delta *= x / ap; summ += delta
            if abs(delta) < abs(summ) * 1e-15: break
        return 1.0 - summ * math.exp(-x + a * math.log(x) - gln)
    # continued fraction for Q(a,x)
    b = x + 1.0 - a; c0 = 1.0 / 1e-300; d = 1.0 / b; h = d
    for i in range(1, 10000):
        an = -i * (i - a); b += 2.0; d = an * d + b
        if abs(d) < 1e-300: d = 1e-300
        c0 = b + an / c0
        if abs(c0) < 1e-300: c0 = 1e-300
        d = 1.0 / d; de = d * c0; h *= de
        if abs(de - 1.0) < 1e-15: break
    return math.exp(-x + a * math.log(x) - gln) * h

if df <= 0:
    if pilot:
        print(f'T={T} N={N} buckets={len(O)} df={df}: PILOT_INSUFFICIENT_POWER (path identity/accounting passed)')
        raise SystemExit(0)
    raise SystemExit(f'bad df={df}')
if not math.isfinite(chi2): raise SystemExit(f'nonfinite chi2={chi2}')
pval = gammaincc(df / 2.0, chi2 / 2.0)
if not math.isfinite(pval): raise SystemExit(f'nonfinite p={pval}')
print(f'T={T} N={N} buckets={len(O)} df={df} chi2={chi2:.3f} p={pval:.4g} (pass p>0.001) sumO={O.sum()} sumE={E.sum():.6f}')
# top-10 4-sigma check
sigma_fail = 0
for i in order[:10]:
    e = N * p[i]; sd = math.sqrt(e * (1 - p[i]))
    if sd > 0 and abs(counts[i] - e) > 4 * sd: sigma_fail += 1
print(f'top-10 4-sigma failures={sigma_fail}; top1 observed={counts[order[0]]} expected={N*p[order[0]]:.2f}')
if pilot:
    print('PILOT_PATH_ACCOUNTING_PASS (statistical power not gated)')
    raise SystemExit(0)
if pval <= 0.001 or sigma_fail: raise SystemExit('DISTRIBUTION FAIL')
print('DIST_CHECK_PASS')
