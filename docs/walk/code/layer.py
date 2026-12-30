def _rmsn(x, w): return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * w
def _clipv(x, th):
    nv = np.linalg.norm(x, axis=-1, keepdims=True); return x * np.minimum(1, th / (nv + 1e-6))

def local_layer(l, B, P):
    """One LOCAL layer visit (refmath 4.x), numpy f32 reference. Returns new (B, P) and details."""
    L = 'model.llm.layers.%d.' % l; a = L + 'attn.'; n = P.shape[0]; d = {}
    if not B: s = P; d['alpha_attn'] = None
    else: s, d['alpha_attn'] = _ar(B + [P], T('model.llm.attn_res.attn_queries.%d' % (l - 1)))
    h = _rmsn(s, T(L + 'attn_norm.weight'))
    q = (h @ T(a + 'wq_du.weight').T).reshape(n, 24, 128); k = h @ T(a + 'wk_dv.weight').T; v = h @ T(a + 'wv_dv.weight').T
    r = (h @ T(a + 'wr_du.weight').T).reshape(n, 24, 16); g = (h @ T(a + 'gate_attn.weight').T).reshape(n, 24, 128); z = h @ T(a + 'attn_sink_proj.weight').T
    k = _sconv(k, T(a + 'k_sconv.weight')[:, 0, :]).reshape(n, 8, 128); v = _sconv(v, T(a + 'v_sconv.weight')[:, 0, :]).reshape(n, 8, 128)
    q = _clipv(q * T(a + 'q_l2_clip.scale'), 16 * np.sqrt(2)); k = _clipv(k, 16 * np.sqrt(2))
    v = v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-6); r = _clipv(r * T(a + 'rel_l2_clip.scale'), 8.0)
    bias = r @ T(a + 'rel_logits_proj.proj')
    kk = k[:, np.arange(24) // 3]; vv = v[:, np.arange(24) // 3]
    Sc = np.einsum('thd,jhd->htj', q, kk) / np.sqrt(128)
    ti, tj = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); dist = ti - tj
    Sc = Sc + np.where(dist >= 0, np.take_along_axis(bias.transpose(1, 0, 2), np.clip(dist, 0, 1023)[None].repeat(24, 0), 2), 0)
    Sc = np.where((dist >= 0) & (dist < 1024), Sc, -np.inf)
    m = np.maximum(Sc.max(-1), z.T); e = np.exp(Sc - m[..., None]); es = np.exp(z.T - m); den = e.sum(-1) + es
    W = e / den[..., None]; d['W'] = W; d['sink'] = es / den
    O = np.einsum('htj,jhd->thd', W, vv) * (1 / (1 + np.exp(-g)))
    A = _sconv(O.reshape(n, 3072) @ T(a + 'wo_ud.weight').T, T(L + 'attn_sconv.weight')[:, 0, :])
    mq = T('model.llm.attn_res.mlp_queries.%d' % l)
    if l % 6 == 0: u, d['alpha_mlp'] = _ar(B + [P, A], mq)
    else: u, d['alpha_mlp'] = _ar(B + [P + A], mq)
    uh = _rmsn(u, T(L + 'mlp_norm.weight'))
    zl = uh @ T(L + 'mlp.gate.weight').T; sg = 1 / (1 + np.exp(-zl)); top = np.argsort(-(sg + T(L + 'mlp.gate.bias')), -1)[:, :8]
    gam = np.take_along_axis(sg, top, -1); gam = 8 * gam / gam.sum(-1, keepdims=True); d['top'] = top; d['gam'] = gam
    Fr = np.zeros_like(uh)
    for e_ in np.unique(top):
        W13 = _deq(l, e_, 'w13'); W2 = _deq(l, e_, 'w2')
        for t, kslot in zip(*np.where(top == e_)):
            hh = W13 @ q4(uh[t]); gg, uu = hh[0::2], hh[1::2]
            act = 4 * np.tanh(gg / 4) / (1 + np.exp(-gg)) * 25 * np.tanh(uu / 25) * gam[t, kslot]
            Fr[t] += W2 @ q4(act)
    F = _sconv(Fr, T(L + 'mlp_sconv.weight')[:, 0, :]); d['A'] = A; d['F'] = F
    if l % 6 == 0: B, P = B + [P], A + F
    else: P = P + A + F
    return B, P, d

def _deq(l, e, w):
    Pn = 'model.llm.layers.%d.mlp.experts.%s_weight' % (l, w)
    b = np.asarray(_raw(Pn)[e]); nib = np.empty((b.shape[0], b.shape[1] * 2), np.uint8); nib[:, 0::2] = b & 15; nib[:, 1::2] = b >> 4
    return E2M1[nib] * np.repeat(E4M3[np.asarray(_raw(Pn + '_scale')[e])], 16, 1) * (T(Pn + '_amax')[e] / T(Pn + '_outer_scale_denominator')[0])

def layer1(tok=5):
    pc = S['pieces']; n = len(pc); rms = lambda v: np.sqrt((v ** 2).mean(-1)); cos = lambda a, b: (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    B0, P0, d0 = local_layer(0, [], S['x0'])
    chk = np.abs(P0 - S['P1']).max() / np.abs(S['P1']).max()
    print('LAYER 1, and the whole state picture.\n')
    print('x0 is ONLY the embedding. Layer 0\'s output is not "x0", it is P. After layer 0 the state is:')
    print('   B = [ x0 ]          block 0: the embedding, closed at the layer-0 border')
    print('   P = A0 + F0         the running partial: everything layers 0.. have written so far\n')
    print('Layer 1 never sees x0 or P directly. It builds its own input by the depth mix:')
    print('   s = alpha_0 * rmsnorm(x0) + alpha_1 * rmsnorm(P)     query = attn_res.attn_queries.0')
    print('Then the same pipeline as layer 0 (own weights layers.1.*). Layer 1 is NOT a border, so:')
    print('   MLP input  = mix over [ x0 , P + A1 ]   (A1 added into the partial, not a separate source)')
    print('   after      : B stays [x0],   P <- P + A1 + F1   (the partial keeps accumulating)\n')
    print('Rule for every layer l:  border (l = 0, 6, 12, 18): close P into B, restart P.  Otherwise: add into P.')
    print('So at layer 6, B = [x0, sum of layers 0-5]. Each block = the sum of 6 layers. The mix reads blocks.\n')
    print('(check: generic layer function reproduces step 13 layer 0 to %.1e relative)\n' % chk)
    hist = [(0, d0, P0)]; B, P = B0, P0
    for l in range(1, 5):
        B, P, d = local_layer(l, B, P); hist.append((l, d, P))
    d1 = hist[1][1]
    print('Layer 1, attention-input mix (weight on x0 | weight on P):')
    for t in range(n): print('   %6s   x0 %.2f | P %.2f   %s' % (pc[t], d1['alpha_attn'][0, t], d1['alpha_attn'][1, t], '#' * int(d1['alpha_attn'][1, t] * 40)))
    print('\nLayer 1, "%s": top experts %s' % (pc[tok], ' '.join('%d(%.2f)' % (e, g) for e, g in zip(d1['top'][tok], d1['gam'][tok]))))
    print('\nLayers 0-4 (all local, all in block 1), token "%s":' % pc[tok])
    print('   layer   alpha on x0 (attn in)   alpha on x0 (mlp in)   rms A   rms F   rms P   cos(P, x0)   sink share (mean)')
    for l, d, Pl in hist:
        aa = '   -   ' if d['alpha_attn'] is None else '%.2f' % d['alpha_attn'][0, tok]
        print('   %3d          %s                  %.2f               %.3f   %.3f   %.3f    %+.3f       %.2f' % (l, aa, d['alpha_mlp'][0, tok], rms(d['A'][tok]), rms(d['F'][tok]), rms(Pl[tok]), cos(Pl[tok], S['x0'][tok]), d['sink'][:, tok].mean()))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].axis('off'); ax[0].set_xlim(0, 10); ax[0].set_ylim(0, 10)
    for y, (lab, c) in zip((8, 5.5), (('B[0] = x0\n(embedding, closed)', '#54A24B'), ('P = A0+F0+A1+F1+...\n(open partial)', '#B279A2'))):
        ax[0].add_patch(plt.Rectangle((0.3, y - 0.9), 3.6, 1.8, fc=c, alpha=0.6, ec='black')); ax[0].text(2.1, y, lab, ha='center', va='center', fontsize=9)
        ax[0].annotate('', xy=(5.6, 6.8), xytext=(3.9, y), arrowprops=dict(arrowstyle='->', lw=1.5))
    ax[0].add_patch(plt.Rectangle((5.6, 5.9), 3.8, 1.8, fc='#FDE3C8', ec='black')); ax[0].text(7.5, 6.8, 'depth mix\nsoftmax(alpha)', ha='center', va='center', fontsize=9)
    ax[0].annotate('', xy=(7.5, 3.4), xytext=(7.5, 5.9), arrowprops=dict(arrowstyle='->', lw=1.5)); ax[0].text(7.5, 2.8, 'layer l input', ha='center', fontsize=10, weight='bold')
    ax[0].annotate('', xy=(2.1, 4.6), xytext=(6.2, 2.6), arrowprops=dict(arrowstyle='->', lw=1.2, color='#B279A2', ls='--')); ax[0].text(3.0, 2.0, 'output A+F added to P\n(border: P closes into B)', fontsize=8, color='#B279A2')
    ax[0].set_title('the state every layer reads and writes')
    ls = [l for l, _, _ in hist]
    ax[1].plot(ls[1:], [d['alpha_attn'][0, tok] for _, d, _ in hist[1:]], 'o-', label='attn input: weight on x0'); ax[1].plot(ls, [d['alpha_mlp'][0, tok] for _, d, _ in hist], 's-', label='mlp input: weight on x0')
    ax[1].set_ylim(0, 1); ax[1].set_xlabel('layer'); ax[1].legend(fontsize=8); ax[1].set_title('"%s": how much each layer reads the raw embedding' % pc[tok])
    ax[2].plot(ls, [rms(Pl[tok]) for _, _, Pl in hist], 'o-', color='#B279A2', label='rms P'); ax[2].plot(ls, [rms(d['A'][tok]) for _, d, _ in hist], 's-', color='#F58518', label='rms A'); ax[2].plot(ls, [rms(d['F'][tok]) for _, d, _ in hist], '^-', color='#E45756', label='rms F')
    ax[2].set_xlabel('layer'); ax[2].legend(fontsize=8); ax[2].set_title('the partial P grows as layers add to it')
    plt.tight_layout(); plt.show()
    S.update(hist=hist, B5=B, P5=P)
    print('\nNext: layer 5, the first GLOBAL layer (3 mix queries q/k/v, separate input norms, dynamic conv,')
    print('log-length factor). Then layer 6: border, B = [x0, block1], and the loop starts. Say next.')
