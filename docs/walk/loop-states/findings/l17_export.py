"""H7 / lens l17-export: is the L17 pass-2 visit (visit 41) the single "export" visit?
Read-only on traces + a few attention weights (no model run). Usage: python -I l17_export.py OUT.json trace1.npz [trace2.npz ...]
"""
import sys, json
import numpy as np
sys.path.insert(0, '/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref')
from ixref.formats import Weights, F32
from ixref import ops

MODEL = '/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
GLOBAL = {5, 11, 17, 23}
w = Weights(MODEL)
LAY = [*range(6), *[l for p in range(3) for l in range(6, 18)], *range(18, 24)]
def vis(l, p=None):
    if l < 6: return l
    if l >= 18: return 42 + l - 18
    return 6 + 12 * p + l - 6

def cosr(a, b):  # row-wise cos
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
def med(x): return float(np.median(x))
def r3(x): return round(float(x), 3)

def attn_probs(z, v):
    """Recompute attention probabilities [24,T,T] and the sink keep factor [T,24] for visit v."""
    l = int(z[f'{v:02}.layer']); T = z[f'{v:02}.q'].shape[0]
    p, a = f'model.llm.layers.{l}.', f'model.llm.layers.{l}.attn.'
    xq = ops.rmsnorm(z[f'{v:02}.in_q'], w(p + ('q_input_norm' if l in GLOBAL else 'attn_norm') + '.weight'))
    rel = ops.linear(xq, w(a + 'wr_du.weight')).reshape(T, 24, 16)
    tau = (1 + 0.1 * np.log(np.maximum((np.arange(T) + 1) / 8192, 1))).astype(F32) if l in GLOBAL else None
    rel = ops.l2_clip(rel, F32(8), w(a + 'rel_l2_clip.scale'), tau)
    bias = ops.bf(rel @ w(a + 'rel_logits_proj.proj'))
    sink = ops.linear(xq, w(a + 'attn_sink_proj.weight'))
    gate = ops.linear(xq, w(a + 'gate_attn.weight'))
    q, k, vv = z[f'{v:02}.q'], z[f'{v:02}.k'], z[f'{v:02}.v']
    dist = np.arange(T)[:, None] - np.arange(T)[None]
    P = np.zeros((24, T, T), F32); keep = np.zeros((T, 24), F32); out = np.zeros((T, 24, 128), F32)
    for h in range(24):
        s = q[:, h] @ k[:, h // 3].T / np.sqrt(F32(128))
        s = s + np.where(dist >= 0, np.take_along_axis(bias[:, h], np.clip(dist, 0, 1023), 1), 0)
        s[dist < 0] = -np.inf
        top = s.max(-1, keepdims=True); e = np.exp(s - top); zz = e.sum(-1, keepdims=True)
        P[h] = e / zz
        keep[:, h] = ops.sigmoid(top[:, 0] + np.log(zz[:, 0]) - sink[:, h])
        out[:, h] = P[h] @ vv[:, h // 3] * keep[:, h, None]
    rec = out.reshape(T, -1) * ops.sigmoid(gate)
    tr = z[f'{v:02}.attn']
    err = float(np.abs(rec - tr).max() / (np.abs(tr).max() + 1e-12))
    return P, keep, err

def attn_stats(P, keep, t0):
    T = P.shape[1]
    ent = -(P * np.log(P + 1e-30)).sum(-1)                       # [24,T]
    dist = (P * (np.arange(T)[:, None] - np.arange(T)[None])[None]).sum(-1)
    m0 = P[:, :, 0]
    selfm = P[:, np.arange(T), np.arange(T)]
    sl = slice(t0, None)
    return dict(entropy=r3(ent[:, sl].mean()), mass_tok0=r3(m0[:, sl].mean()), self_mass=r3(selfm[:, sl].mean()),
                mean_dist=r3(dist[:, sl].mean()), sink_keep=r3(keep[sl].mean()),
                sink_keep_min_head=r3(keep[sl].mean(0).min()))

def js(P, Q):
    M = 0.5 * (P + Q)
    kl = lambda A: (A * (np.log(A + 1e-30) - np.log(M + 1e-30))).sum(-1)
    return 0.5 * (kl(P) + kl(Q))  # nats, [24,T]

def overlap(a, b):  # [T,8] ids -> count of shared experts per token
    return np.array([len(set(x) & set(y)) for x, y in zip(a, b)])

def wover(a, ga, b, gb):  # gamma-weighted overlap: sum min of normalised weights
    out = []
    for x, gx, y, gy in zip(a, ga, b, gb):
        dx = dict(zip(x, gx / gx.sum())); dy = dict(zip(y, gy / gy.sum()))
        out.append(sum(min(dx[e], dy[e]) for e in dx if e in dy))
    return np.array(out)

def cross_token_baseline(ids, t0):
    T = len(ids); s = [len(set(ids[i]) & set(ids[j])) for i in range(t0, T) for j in range(t0, T) if i != j]
    return float(np.mean(s))

def topshare(x, k=3):
    e = (x * x).mean(0); return float(np.sort(e)[::-1][:k].sum() / e.sum())

def analyse(path):
    z = np.load(path)
    toks = z['tokens']; T = len(toks); t0 = 1   # token 0 is BOS or the sink: excluded
    S = lambda v, n: z[f'{v:02}.{n}'][t0:]
    R = dict(trace=path.split('/')[-1], T=int(T))
    # 1. every visit: contribution c=A+F vs its input partial
    vt = []
    for v in range(48):
        l = int(z[f'{v:02}.layer']); pin, A, F = S(v, 'partial_in'), S(v, 'A'), S(v, 'F'); c = A + F
        n_in = np.linalg.norm(pin, axis=-1)
        vt.append(dict(v=v, l=l, cos_c_in=r3(med(cosr(c, pin))), ratio=r3(med(np.linalg.norm(c, axis=-1) / n_in)),
                       cos_A_in=r3(med(cosr(A, pin))), cos_F_in=r3(med(cosr(F, pin))),
                       rA=r3(med(np.linalg.norm(A, axis=-1) / n_in)), rF=r3(med(np.linalg.norm(F, axis=-1) / n_in)),
                       cos_c_inq=r3(med(cosr(c, S(v, 'in_q')))), cos_c_moex=r3(med(cosr(c, S(v, 'moe_x')))),
                       cos_out_in=r3(med(cosr(S(v, 'partial_out'), pin))) if l % 6 else None,
                       cos_A_F=r3(med(cosr(A, F)))))
    R['visits'] = vt
    # per-token distribution for the three focus visits
    foc = {}
    for name, v in [('L17p0', 17), ('L17p1', 29), ('L17p2', 41), ('L11p2', 35), ('L23', 47), ('L16p2', 40), ('L12p2', 36)]:
        pin, c = S(v, 'partial_in'), S(v, 'A') + S(v, 'F')
        cc = cosr(c, pin)
        foc[name] = dict(cos_q10=r3(np.quantile(cc, .1)), cos_q90=r3(np.quantile(cc, .9)), frac_cos_lt_0p2=r3((np.abs(cc) < 0.2).mean()),
                         ratio_q10=r3(np.quantile(np.linalg.norm(c, axis=-1) / np.linalg.norm(pin, axis=-1), .1)),
                         ratio_q90=r3(np.quantile(np.linalg.norm(c, axis=-1) / np.linalg.norm(pin, axis=-1), .9)))
    R['focus_tokens'] = foc
    # 2. where does B3 rotate? same-layer partial_out, pass p vs pass p-1, L12..17 (and L6..11)
    rot = {}
    for l in range(6, 18):
        o = [S(vis(l, p), 'partial_out') for p in range(3)]
        c_ = [S(vis(l, p), 'A') + S(vis(l, p), 'F') for p in range(3)]
        rot[l] = dict(cos_out_01=r3(med(cosr(o[0], o[1]))), cos_out_12=r3(med(cosr(o[1], o[2]))),
                      cos_c_01=r3(med(cosr(c_[0], c_[1]))), cos_c_12=r3(med(cosr(c_[1], c_[2]))), cos_c_02=r3(med(cosr(c_[0], c_[2]))),
                      top3_out=[r3(topshare(x)) for x in o])
    R['rotation_by_layer'] = rot
    # share of B3^2 written by L17 p2, and tap40 vs B3^1/B3^2
    B31, B32, t40 = S(29, 'partial_out'), S(41, 'partial_out'), S(41, 'partial_in')
    c41 = S(41, 'A') + S(41, 'F')
    R['b3'] = dict(cos_B31_B32=r3(med(cosr(B31, B32))), cos_tap40_B31=r3(med(cosr(t40, B31))), cos_tap40_B32=r3(med(cosr(t40, B32))),
                   cos_c41_B32=r3(med(cosr(c41, B32))), energy_c41_over_B32=r3(med((c41 ** 2).sum(-1) / (B32 ** 2).sum(-1))),
                   cos_tap28_B31=r3(med(cosr(S(29, 'partial_in'), B31))), cos_c29_B31=r3(med(cosr(S(29, 'A') + S(29, 'F'), B31))),
                   top3_tap40=r3(topshare(t40)), top3_B31=r3(topshare(B31)), top3_B32=r3(topshare(B32)), top3_c41=r3(topshare(c41)),
                   top3_dims_c41=[int(d) for d in np.argsort(-(c41 ** 2).mean(0))[:3]], top3_dims_B31=[int(d) for d in np.argsort(-(B31 ** 2).mean(0))[:3]])
    # does c41 cancel B3^1's massive dims? projection of c41 on tap40 massive dims
    md = np.argsort(-(t40 ** 2).mean(0))[:3]
    R['b3']['massive_dims_tap40'] = [int(d) for d in md]
    R['b3']['c41_on_tap40_massive_signed'] = r3(med((c41[:, md] * t40[:, md]).sum(-1) / (t40[:, md] ** 2).sum(-1)))
    # 3. experts: overlap between passes per core layer
    ex = {}
    for l in range(6, 18):
        I = [z[f'{vis(l, p):02}.ids'][t0:] for p in range(3)]; G = [z[f'{vis(l, p):02}.gamma'][t0:] for p in range(3)]
        X = [S(vis(l, p), 'moe_x') for p in range(3)]
        ex[l] = dict(ov01=r3(overlap(I[0], I[1]).mean()), ov12=r3(overlap(I[1], I[2]).mean()), ov02=r3(overlap(I[0], I[2]).mean()),
                     wov12=r3(wover(I[1], G[1], I[2], G[2]).mean()), wov01=r3(wover(I[0], G[0], I[1], G[1]).mean()),
                     base_cross_tok=[r3(cross_token_baseline(I[p], 0)) for p in range(3)],
                     cos_moex_01=r3(med(cosr(X[0], X[1]))), cos_moex_12=r3(med(cosr(X[1], X[2]))),
                     n_distinct=[int(len(np.unique(I[p]))) for p in range(3)],
                     ov12_le2=r3((overlap(I[1], I[2]) <= 2).mean()))
    R['experts'] = ex
    # 4. KV and q across passes (what a cross-pass KV share would reuse)
    kv = {}
    for l in range(6, 18):
        d = {}
        for n in ('k', 'v', 'q'):
            a = [S(vis(l, p), n) for p in range(3)]
            d[n + '01'] = r3(med(cosr(a[0], a[1]))); d[n + '12'] = r3(med(cosr(a[1], a[2]))); d[n + '02'] = r3(med(cosr(a[0], a[2])))
        kv[l] = d
    R['kv_cross_pass'] = kv
    # 5. attention patterns
    at = {}; errs = {}; Ps = {}
    for l in [11, 16, 17]:
        for p in range(3):
            v = vis(l, p); P, keep, err = attn_probs(z, v); Ps[v] = P; errs[v] = err
            at[f'L{l}p{p}'] = attn_stats(P, keep, t0)
    for v in [5, 47]:
        P, keep, err = attn_probs(z, v); errs[v] = err; at[f'L{z[f"{v:02}.layer"]}'] = attn_stats(P, keep, t0)
    jsd = {}
    for l in [11, 16, 17]:
        a, b, c = (Ps[vis(l, p)] for p in range(3))
        jsd[f'L{l}'] = dict(js01=r3(js(a, b)[:, t0:].mean()), js12=r3(js(b, c)[:, t0:].mean()), js02=r3(js(a, c)[:, t0:].mean()),
                            argmax_agree12=r3((a.argmax(-1) == b.argmax(-1))[:, t0:].mean()) if False else r3((b.argmax(-1) == c.argmax(-1))[:, t0:].mean()),
                            argmax_agree01=r3((a.argmax(-1) == b.argmax(-1))[:, t0:].mean()))
    jsd['L16p2_vs_L17p2'] = r3(js(Ps[40], Ps[41])[:, t0:].mean())
    R['attn'] = at; R['attn_js'] = jsd; R['attn_recon_relerr'] = {str(k): float(f'{e:.2e}') for k, e in errs.items()}
    return R

if __name__ == '__main__':
    out = [analyse(p) for p in sys.argv[2:]]
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print('ok', len(out))
