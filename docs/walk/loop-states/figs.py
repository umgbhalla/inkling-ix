"""Figures for docs/walk/16-loop-states.md, computed from the CPU ixref traces.
usage: RUNS=<dir with t*.npz> python -I docs/walk/loop-states/figs.py   (writes docs/walk/img/16-*.png)"""
import os, sys, json, subprocess, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); IMG = os.path.join(HERE, '..', 'img'); REPO = os.path.join(HERE, '..', '..', '..')
RUNS = os.environ.get('RUNS', '/Users/umang/.claude/jobs/4e80c85d/tmp/runs')
TEXTS = ['t1_prose64', 't2_code64', 't3_chat64', 't4_num64', 't5_rep64', 't6_test16bos']
LAB = {'t1_prose64': 'prose', 't2_code64': 'code', 't3_chat64': 'chat', 't4_num64': 'numbers', 't5_rep64': 'repeat', 't6_test16bos': 'test16'}
COL = dict(zip(TEXTS, ['#4C78A8', '#F58518', '#54A24B', '#E45756', '#B279A2', '#9E9E9E']))
Z = {t: np.load(os.path.join(RUNS, t + '.npz')) for t in TEXTS}
cos = lambda a, b: (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
po = lambda z, v: z['%02d.partial_out' % v][1:].astype(np.float64)       # drop BOS
pi = lambda z, v: z['%02d.partial_in' % v][1:].astype(np.float64)
def save(name): plt.tight_layout(); plt.savefig(os.path.join(IMG, name), dpi=80, bbox_inches='tight'); plt.close('all'); print(name)

# 1. state map (graphviz)
DOT = r'''digraph S { rankdir=LR; nodesep=0.25; ranksep=0.35; fontname=Helvetica; node [fontname=Helvetica, fontsize=11, style=filled, shape=box, fillcolor=white]; edge [fontsize=9, color="#555555"];
 x0 [label="x0\nembedding", fillcolor="#EAF4E4"];
 pre [label="prelude\nL0-5  (visits 0-5)", fillcolor="#F2F2F2"]; B1 [label="B1\nsum L0-5", shape=cylinder, fillcolor="#E5D3EC"];
 subgraph cluster_p0 { label="pass 0  (visits 6-17)"; color="#4C78A8"; a0 [label="L6-11"]; B20 [label="B2^0", shape=cylinder, fillcolor="#E5D3EC"]; b0 [label="L12-17"]; B30 [label="B3^0", shape=cylinder, fillcolor="#E5D3EC"]; a0->B20->b0->B30; }
 subgraph cluster_p1 { label="pass 1  (visits 18-29)"; color="#4C78A8"; a1 [label="L6-11"]; B21 [label="B2^1", shape=cylinder, fillcolor="#E5D3EC"]; b1 [label="L12-17"]; B31 [label="B3^1", shape=cylinder, fillcolor="#E5D3EC"]; a1->B21->b1->B31; }
 subgraph cluster_p2 { label="pass 2  (visits 30-41)"; color="#E45756"; a2 [label="L6-11"]; B22 [label="B2^2", shape=cylinder, fillcolor="#E5D3EC"]; b2 [label="L12-16"]; t40 [label="tap 40\n(input of L17 p2)", fillcolor="#FDE3C8"]; l17 [label="L17 pass 2\nEXPORT visit\nwrite cos 0.03-0.11", fillcolor="#F8C9C4", color="#C0392B", penwidth=2]; B32 [label="B3^2\nrotated: cos 0.10-0.24\nto B3^1", shape=cylinder, fillcolor="#F8C9C4"]; a2->B22->b2->t40->l17->B32; }
 coda [label="coda L18-23\n(visits 42-47)", fillcolor="#F2F2F2"]; f46 [label="f46\n(input of L23)", fillcolor="#FDE3C8"]; y [label="y\nfinal state", fillcolor="#EAF4E4"]; head [label="output head\n0.80 on coda block\n0.08-0.14 on B3^2", fillcolor="#DDE8F5"];
 inc [label="incoai drafter\ntaps 4, 22, 40 + y", shape=note, fillcolor="#FFF3C4"]; rh [label="RedHat drafter\nx0, 40, 41, 46 + y", shape=note, fillcolor="#FFF3C4"];
 x0->pre->B1; B1->a0 [label="restart"]; B1->a1 [label="restart"]; B1->a2 [label="restart"];
 B20->a1 [label="bank", style=dashed, color="#B279A2"]; B30->a1 [label="bank", style=dashed, color="#B279A2"];
 B21->a2 [label="bank", style=dashed, color="#B279A2"]; B31->a2 [label="bank\n(L6 keeps only\n0.01-0.18 of restart)", style=dashed, color="#B279A2"];
 B32->coda [label="coda attn reads\n0.27-0.83"]; coda->f46->y->head;
 x0->rh [style=dotted]; t40->inc [style=dotted]; t40->rh [style=dotted]; B32->rh [style=dotted]; f46->rh [style=dotted]; y->inc [style=dotted]; y->rh [style=dotted]; B1->inc [label="tap 4 ~ B1", style=dotted]; B21->inc [label="tap 22 ~ B2^1", style=dotted];
}'''
subprocess.run(['dot', '-Tpng', '-Gdpi=90', '-o', os.path.join(IMG, '16-state-map.png')], input=DOT.encode(), check=True); print('16-state-map.png')

# 2. write cosine per visit (A+F vs partial_in)
fig, ax = plt.subplots(figsize=(15, 4.2))
for t in TEXTS:
    z = Z[t]; c = [np.median(cos(po(z, v) - pi(z, v), pi(z, v))) if v not in (0, 6, 12, 18, 24, 30, 36, 42) else np.nan for v in range(48)]
    ax.plot(range(48), c, 'o-', ms=3, lw=1, color=COL[t], label=LAB[t])
for x in (5.5, 17.5, 29.5, 41.5): ax.axvline(x, color='grey', lw=0.6)
ax.annotate('L17 pass 2: writes almost\northogonal to its input', xy=(41, 0.07), xytext=(31, -0.35), arrowprops=dict(arrowstyle='->'), fontsize=10, color='#C0392B')
ax.set_xticks([2.5, 11.5, 23.5, 35.5, 44.5]); ax.set_xticklabels(['prelude', 'pass 0', 'pass 1', 'pass 2', 'coda']); ax.set_ylabel('cos(write, input)')
ax.set_title('How much each visit writes along what is already there (median over tokens; block-border visits omitted)'); ax.legend(ncol=6, fontsize=8); save('16-write-cos.png')

# 3. rotation scatter + massive-dim share
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for t in TEXTS:
    z = Z[t]; b0, b1, b2 = po(z, 17), po(z, 29), po(z, 41)
    ax[0].scatter(cos(b0, b1), cos(b1, b2), s=12, color=COL[t], label=LAB[t], alpha=0.8)
ax[0].plot([0, 1], [0, 1], ':', color='grey'); ax[0].set_xlim(0.6, 1.0); ax[0].set_ylim(-0.2, 1.0)
ax[0].set_xlabel('cos(B3 pass 0, B3 pass 1)'); ax[0].set_ylabel('cos(B3 pass 1, B3 pass 2)'); ax[0].legend(fontsize=8); ax[0].set_title('each dot = one token: pass 0->1 barely moves, pass 1->2 rotates')
dims = [2027, 2230, 378]; w = 0.13
for i, t in enumerate(TEXTS):
    z = Z[t]; sh = [np.median((po(z, v)[:, dims] ** 2).sum(-1) / (po(z, v) ** 2).sum(-1)) for v in (17, 29, 41)]
    ax[1].bar(np.arange(3) + (i - 2.5) * w, sh, w, color=COL[t], label=LAB[t])
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['B3 pass 0', 'B3 pass 1', 'B3 pass 2']); ax[1].set_ylabel('share of energy in dims 2027, 2230, 378')
ax[1].set_title('pass 2 drops the 3 massive dims'); ax[1].legend(fontsize=8); save('16-rotation.png')

# 4. pass-to-pass cosine per layer + expert overlap
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for t in TEXTS:
    z = Z[t]; L = range(6, 18)
    c01 = [np.median(cos(z['%02d.A' % (l)][1:] + z['%02d.F' % l][1:], z['%02d.A' % (l + 12)][1:] + z['%02d.F' % (l + 12)][1:])) for l in L]
    c12 = [np.median(cos(z['%02d.A' % (l + 12)][1:] + z['%02d.F' % (l + 12)][1:], z['%02d.A' % (l + 24)][1:] + z['%02d.F' % (l + 24)][1:])) for l in L]
    ax[0].plot(L, c01, 'o--', color=COL[t], ms=3, lw=0.8); ax[0].plot(L, c12, 's-', color=COL[t], ms=4, lw=1.4, label=LAB[t])
    ov = lambda a, b: np.mean([len(set(a[i]) & set(b[i])) for i in range(1, len(a))])
    o01 = [ov(z['%02d.ids' % l], z['%02d.ids' % (l + 12)]) for l in L]; o12 = [ov(z['%02d.ids' % (l + 12)], z['%02d.ids' % (l + 24)]) for l in L]
    ax[1].plot(L, o01, 'o--', color=COL[t], ms=3, lw=0.8); ax[1].plot(L, o12, 's-', color=COL[t], ms=4, lw=1.4, label=LAB[t])
ax[0].set_title('same layer, next pass: cos of what the layer writes\n(dashed = pass 0->1, solid = pass 1->2)'); ax[0].set_xlabel('layer'); ax[0].legend(fontsize=8)
ax[1].set_title('experts shared with the same layer in the previous pass (of 8)\n(dashed = pass 0->1, solid = pass 1->2)'); ax[1].set_xlabel('layer'); ax[1].set_ylim(0, 8)
save('16-pass-compare.png')

# 5. bank routing: weight on B2 per layer x stream, pass 1 and 2
sys.path.insert(0, os.path.join(REPO, 'ref'))
from ixref.formats import Weights
W = Weights('/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors')
MQ = np.asarray(W('model.llm.middle_cycle_cross_pass_queries'), np.float64); MK = np.asarray(W('model.llm.middle_cycle_cross_pass_kv_queries'), np.float64)
def wB2(b2, b3, q):
    X = np.stack([b2, b3]); r = 1 / np.sqrt((X ** 2).mean(-1) + 1e-6); lg = (X @ q) / 48 * r
    e = np.exp(lg - lg.max(0)); return (e / e.sum(0))[0]
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
for p in (1, 2):
    M = np.zeros((4, 12))
    for t in TEXTS[:5]:
        z = Z[t]; b2, b3 = po(z, 11 + 12 * (p - 1)), po(z, 17 + 12 * (p - 1))
        for j in range(12):
            for s, q in enumerate((MQ[2 * j], MK[2 * j], MK[2 * j + 1], MQ[2 * j + 1])): M[s, j] += wB2(b2, b3, q).mean() / 5
    im = ax[p - 1].imshow(M, cmap='Purples', vmin=0, vmax=1, aspect='auto'); ax[p - 1].set_yticks(range(4)); ax[p - 1].set_yticklabels(['attn (q)', 'k', 'v', 'mlp'])
    ax[p - 1].set_xticks(range(12)); ax[p - 1].set_xticklabels(['L%d' % l for l in range(6, 18)])
    for s in range(4):
        for j in range(12): ax[p - 1].text(j, s, '%.2f' % M[s, j], ha='center', va='center', fontsize=7, color='white' if M[s, j] > 0.5 else 'black')
    ax[p - 1].set_title('pass %d: message weight on B2 (rest = B3) of the previous pass' % p)
save('16-bank-routing.png')

# 6. measured summary bars (numbers from findings, [M])
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].bar(['exit\npass 0', 'exit\npass 1', 'exit\npass 2', 'f46\n(L22 out)', 'B4\n(coda)'], [0.20, 0.25, 0.39, 0.83, 0.93], color=['#BDBDBD', '#9E9E9E', '#757575', '#F58518', '#54A24B'])
ax[0].set_ylim(0, 1); ax[0].set_title('agreement with the final top-1 if you stop here\n(convergence.md; f46/B4 = midpoints of 0.76-0.90 / 0.87-1.00)', fontsize=10)
ax[1].bar(['int8\nper-tensor', 'int8\nper-row', 'int8 row +\n16 bf16 dims', 'int8 row\non h=rmsnorm(fc)'], [0.172, 0.135, 0.016, 0.012], color=['#E45756', '#F58518', '#54A24B', '#4C78A8'])
ax[1].set_title('drafter tap 22: relative error of the token-specific part\n(precision.md)', fontsize=10)
ax[2].bar(['partial\n(what is fed)', 'mixed\nstream', 'mixed,\nrescaled', 'y only'], [2.01, 1.58, 1.94, 0.21], color=['#54A24B', '#E45756', '#F58518', '#BDBDBD'], label='RedHat')
ax[2].scatter(range(4), [1.87, 1.81, 1.83, 0.31], color='black', zorder=3, label='incoai'); ax[2].legend(fontsize=8)
ax[2].set_title('real drafters, tokens kept per check by feed\n(mixed-vs-partial.md)', fontsize=10)
save('16-measured.png')

# 7. effective rank (participation ratio of centred states, pooled)
def pr(X):
    X = X - X.mean(0); s = np.linalg.svd(X, compute_uv=False) ** 2; return s.sum() ** 2 / (s ** 2).sum()
st = {'x0': lambda z: pi(z, 0), 'B1': lambda z: po(z, 5), 'B2^1': lambda z: po(z, 23), 'B3^0': lambda z: po(z, 17), 'B3^1': lambda z: po(z, 29), 'tap40': lambda z: po(z, 40), 'B3^2': lambda z: po(z, 41), 'f46': lambda z: po(z, 46), 'y': lambda z: z['y'][1:].astype(np.float64)}
vals = {k: pr(np.vstack([f(Z[t]) for t in TEXTS[:5]])) for k, f in st.items()}
fig, ax = plt.subplots(figsize=(12, 3.8)); ax.bar(list(vals), list(vals.values()), color='#B279A2')
for i, v in enumerate(vals.values()): ax.text(i, v + 1, '%.0f' % v, ha='center', fontsize=9)
ax.set_title('effective rank (participation ratio) of each state, 5 texts pooled, mean removed: all high, no cheap low-rank compression'); save('16-rank.png')
