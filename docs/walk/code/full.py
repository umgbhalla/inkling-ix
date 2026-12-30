# Full forward pass of Inkling-2-Mini (numpy f32 reference of spec/refmath.md), with per-visit probes.
H = 2304; GLOB = {5, 11, 17, 23}
_E4ALL = np.unique(E4M3[np.isfinite(E4M3) & (np.abs(E4M3) <= 448)])
def _ctrl(l, lam, d, m):
    C = 'model.llm.layers.%d.controllers.%s.' % (l, lam)
    nrm = lambda x: x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
    hh = np.concatenate([nrm(d), nrm(m)], -1) @ T(C + 'down_weight').T
    gam = np.tanh(hh @ T(C + 'gain_weight').T); phi = np.tanh(hh @ T(C + 'forget_weight').T)
    return (1 - phi) * d + gam * m, dict(keep=1 - phi, gain=gam)
def _dconv(x, xi, a):
    w = T(a + 'static_w'); A = (xi @ T(a + 'weight_proj').T).reshape(-1, 8, 4)    # [T, heads, lag]
    n = x.shape[0]; y = x.copy()                                                  # + current (residual)
    for lag in range(4):
        xs = np.vstack([np.zeros((lag, x.shape[1])), x[:n - lag]])
        y += (w[lag][None] + np.repeat(A[:, :, lag], 128, 1)) * xs
    return y / 3
def _q8(x):   # MXFP8 activation quant per 32-block (refmath X2), approx
    out = np.empty_like(x)
    for i in range(0, len(x), 32):
        b = x[i:i + 32]; raw = np.abs(b).max() / 448
        e = 0 if raw <= 2 ** -127 else int(np.ceil(np.log2(raw)))
        out[i:i + 32] = _near(np.clip(b * 2.0 ** -e, -448, 448), _E4ALL) * 2.0 ** e
    return out
def _deq8(l, e, w):
    Pn = 'model.llm.layers.%d.mlp.experts.%s_weight' % (l, w)
    return E4M3[np.asarray(_raw(Pn)[e])] * np.repeat(2.0 ** (np.asarray(_raw(Pn + '_scale')[e]).astype(np.float32) - 127), 32, 1)

def visit(l, p, B, P, bank):
    L = 'model.llm.layers.%d.' % l; a = L + 'attn.'; n = P.shape[0]; d = dict(l=l, p=p); g_ = l in GLOB
    loop = 6 <= l < 18 and p >= 1; j = l - 6
    if not B: ss = [P] * (3 if g_ else 1); d['alpha_attn'] = None
    else:
        Q = T('model.llm.attn_res.attn_queries.%d' % (l - 1))
        if g_: res = [_ar(B + [P], Q[i]) for i in range(3)]; ss = [r[0] for r in res]; d['alpha_attn'] = res[0][1]
        else: s, d['alpha_attn'] = _ar(B + [P], Q); ss = [s]
    if loop:
        if len(ss) == 1: ss = ss * 3
        MQ, MK = T('model.llm.middle_cycle_cross_pass_queries'), T('model.llm.middle_cycle_cross_pass_kv_queries')
        qs = {'attn': MQ[2 * j], 'k': MK[2 * j], 'v': MK[2 * j + 1]}; d['ctrl'] = {}
        for i, lam in enumerate(('attn', 'k', 'v')):
            m, d['alpha_msg_' + lam] = _ar(bank, qs[lam]); ss[i], d['ctrl'][lam] = _ctrl(l, lam, ss[i], m)
    if g_: xq, xk, xv = (_rmsn(s, T(L + nm + '_input_norm.weight')) for s, nm in zip(ss, ('q', 'k', 'v')))
    elif len(ss) == 3: xq, xk, xv = (_rmsn(s, T(L + 'attn_norm.weight')) for s in ss)
    else: xq = xk = xv = _rmsn(ss[0], T(L + 'attn_norm.weight'))
    q = (xq @ T(a + 'wq_du.weight').T).reshape(n, 24, 128); r = (xq @ T(a + 'wr_du.weight').T).reshape(n, 24, 16)
    g = (xq @ T(a + 'gate_attn.weight').T).reshape(n, 24, 128); z = xq @ T(a + 'attn_sink_proj.weight').T
    k = xk @ T(a + 'wk_dv.weight').T; v = xv @ T(a + 'wv_dv.weight').T
    if g_: k = _dconv(k, xk, a + 'k_sconv.'); v = _dconv(v, xv, a + 'v_sconv.')
    else: k = _sconv(k, T(a + 'k_sconv.weight')[:, 0, :]); v = _sconv(v, T(a + 'v_sconv.weight')[:, 0, :])
    tau = (1 + 0.1 * np.log(np.maximum(np.arange(1, n + 1) / 8192, 1)))[:, None, None] if g_ else 1.0
    q = _clipv(q * T(a + 'q_l2_clip.scale'), 16 * np.sqrt(2)) * tau; k = _clipv(k.reshape(n, 8, 128), 16 * np.sqrt(2))
    v = v.reshape(n, 8, 128); v = v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-6); r = _clipv(r * T(a + 'rel_l2_clip.scale'), 8.0) * tau
    bias = r @ T(a + 'rel_logits_proj.proj'); kk = k[:, np.arange(24) // 3]; vv = v[:, np.arange(24) // 3]
    Sc = np.einsum('thd,jhd->htj', q, kk) / np.sqrt(128)
    ti, tj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); dist = ti - tj
    Sc = Sc + np.where((dist >= 0) & (dist < 1024), np.take_along_axis(bias.transpose(1, 0, 2), np.clip(dist, 0, 1023)[None].repeat(24, 0), 2), 0)
    Sc = np.where((dist >= 0) & ((dist < 1024) | g_), Sc, -np.inf)
    m_ = np.maximum(Sc.max(-1), z.T); e = np.exp(Sc - m_[..., None]); es = np.exp(z.T - m_); den = e.sum(-1) + es
    W = e / den[..., None]; d['W'] = W; d['sink'] = es / den
    O = np.einsum('htj,jhd->thd', W, vv) * (1 / (1 + np.exp(-g)))
    A = _sconv(O.reshape(n, 3072) @ T(a + 'wo_ud.weight').T, T(L + 'attn_sconv.weight')[:, 0, :])
    mq = T('model.llm.attn_res.mlp_queries.%d' % l)
    if l % 6 == 0: u, d['alpha_mlp'] = _ar(B + [P, A], mq)
    else: u, d['alpha_mlp'] = _ar(B + [P + A], mq)
    if loop:
        m, d['alpha_msg_mlp'] = _ar(bank, MQ[2 * j + 1]); u, d['ctrl']['mlp'] = _ctrl(l, 'mlp', u, m)
    uh = _rmsn(u, T(L + 'mlp_norm.weight'))
    zl = uh @ T(L + 'mlp.gate.weight').T; sg = 1 / (1 + np.exp(-zl)); top = np.argsort(-(sg + T(L + 'mlp.gate.bias')), -1)[:, :8]
    gam = np.take_along_axis(sg, top, -1); gam = 8 * gam / gam.sum(-1, keepdims=True); d['top'] = top; d['gam'] = gam
    Fr = np.zeros_like(uh); fp4 = l < 20
    for e_ in np.unique(top):
        if fp4: W13, W2, qa = _deq(l, e_, 'w13'), _deq(l, e_, 'w2'), q4
        else: W13, W2, qa = _deq8(l, e_, 'w13'), _deq8(l, e_, 'w2'), _q8
        for t, ks in zip(*np.where(top == e_)):
            hh = W13 @ qa(uh[t]); gg, uu = hh[0::2], hh[1::2]
            Fr[t] += W2 @ qa(4 * np.tanh(gg / 4) / (1 + np.exp(-gg)) * 25 * np.tanh(uu / 25) * gam[t, ks])
    F = _sconv(Fr, T(L + 'mlp_sconv.weight')[:, 0, :]); d['A'] = A; d['F'] = F
    if l % 6 == 0: B, P = B + [P], A + F
    else: P = P + A + F
    return B, P, d

def _unembed_topk(y, kk=10):
    h = HDR['model.llm.unembed.weight']; a0, b0 = h['data_offsets']; raw = np.memmap(FILE, np.uint16, 'r', BASE + a0, (b0 - a0) // 2).reshape(h['shape'])
    lg = np.empty((y.shape[0], 200058), np.float32)
    for i in range(0, 200058, 25000):
        Wc = (raw[i:min(i + 25000, 200058)].astype(np.uint32) << 16).view(np.float32); lg[:, i:i + Wc.shape[0]] = y @ Wc.T
    return 30 * np.tanh(lg / 30)
def head(B, P):
    y, al = _ar(B + [P], T('model.llm.attn_res.output_query')); y = _rmsn(y, T('model.llm.norm.weight'))
    return _unembed_topk(y), al

def full_pass(lens=True, log=print):
    x0 = S['x0']; trace = []; lensout = []
    def probe(B, P, tag):
        if lens: lg, _ = head(B, P); lensout.append((tag, lg))
    B, P = [], x0
    for l in range(6):
        B, P, d = visit(l, 0, B, P, None); trace.append(d); probe(B, P, 'L%d' % l); log('  visit L%d done' % l)
    Bpre, Ppre = list(B), P; bank = None
    for p in range(3):
        B, P = list(Bpre), Ppre
        for l in range(6, 18):
            B, P, d = visit(l, p, B, P, bank); trace.append(d); probe(B, P, 'L%d.p%d' % (l, p)); log('  visit L%d pass %d done' % (l, p))
        bank = [B[2], P]
    for l in range(18, 24):
        B, P, d = visit(l, 0, B, P, None); trace.append(d); probe(B, P, 'L%d' % l); log('  visit L%d done' % l)
    logits, alpha_out = head(B, P)
    S.update(trace=trace, lens=lensout, logits=logits, alpha_out=alpha_out, Bfin=B, Pfin=P)
    return logits
