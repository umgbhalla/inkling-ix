E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
_E4P = np.unique(E4M3[np.isfinite(E4M3) & (E4M3 >= 0) & (E4M3 <= 448)])
def _raw(name):
    h = HDR[name]; a, b = h['data_offsets']; return np.memmap(FILE, np.uint8, 'r', BASE + a, (b - a,)).reshape(h['shape'])
def _near(x, grid):
    i = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1); lo, hi = grid[i - 1], grid[i]
    return np.where(x - lo <= hi - x, lo, hi)
def deq(e, w='w13'):
    P = 'model.llm.layers.0.mlp.experts.%s_weight' % w
    b = np.asarray(_raw(P)[e]); nib = np.empty((b.shape[0], b.shape[1] * 2), np.uint8); nib[:, 0::2] = b & 15; nib[:, 1::2] = b >> 4
    sc = E4M3[np.asarray(_raw(P + '_scale')[e])]
    return E2M1[nib] * np.repeat(sc, 16, 1) * (T(P + '_amax')[e] / T(P + '_outer_scale_denominator')[0]), nib, sc
def q4(x):
    # NVFP4 activation quant (refmath Q2), numpy approximation: per-row amax, 16-blocks, pick scale /6 or /4 by error
    A = np.abs(x).max(); enc = 1536 / A; dec = 1 / enc; out = np.empty_like(x)
    for i in range(0, len(x), 16):
        xb = x[i:i + 16]; bm = np.abs(xb).max(); best = None
        for d in (6, 4):
            s = _near(np.array([min(bm * enc / d, 448)]), _E4P)[0]
            q = np.sign(xb) * _near(np.minimum(np.abs(xb) / (s * dec), 6), E2M1[:8].copy()) if s > 0 else 0 * xb
            y = q * s * dec; err = np.abs(y - xb).sum()
            if best is None or err < best[0]: best = (err, y)
        out[i:i + 16] = best[1]
    return out
def _expert(e, x, gam):
    W13, _, _ = deq(e, 'w13'); W2, _, _ = deq(e, 'w2')
    xq = q4(x); h13 = W13 @ xq; g, u = h13[0::2], h13[1::2]
    act = 4 * np.tanh(g / 4) * (1 / (1 + np.exp(-g))) * 25 * np.tanh(u / 25) * gam
    return W2 @ q4(act), dict(xq=xq, g=g, u=u, act=act)

def next13(tok=5):
    pc = S['pieces']; uh = S['uh']; top = S['top']; gam = S['gam']; n = len(pc)
    print('STEP 13: the 8 experts. Each expert = a small 2-matmul MLP. Weights are 4-bit (NVFP4).\n')
    W, nib, sc = deq(top[tok, 0], 'w13'); P = 'model.llm.layers.0.mlp.experts.w13_weight'
    print('13a  unpack 4-bit weights (expert %d, row 0, first 16 numbers = one block):' % top[tok, 0])
    print('   4-bit codes  ' + ' '.join('%2d' % c for c in nib[0, :16]))
    print('   code->value  ' + ' '.join('%4g' % v for v in E2M1[nib[0, :16]]) + '     (codes mean 0,.5,1,1.5,2,3,4,6 and minus)')
    print('   x block scale %.4g (8-bit e4m3, one per 16)   x amax/denom = %.4g / %.0f   (one per expert)' % (sc[0, 0], T(P + '_amax')[top[tok, 0]], T(P + '_outer_scale_denominator')[0]))
    print('   = real weights ' + ' '.join('%+.4f' % v for v in W[0, :8]) + ' ...')
    print('   storage: 0.5 byte/weight + 1/16 byte scale = 0.5625 B vs 2 B bf16  (3.6x smaller)\n')
    F_raw = np.zeros_like(uh); info = {}
    print('13b  per token: quantize input to 4-bit too, then for each of its 8 experts:')
    print('   h13 = W13 x u^     2304 -> 2304, rows alternate gate / up  -> g [1152], u [1152]')
    print('   act = 4tanh(g/4) * sigmoid(g) * 25tanh(u/25) * weight_k     ("capped SwiGLU")')
    print('   y   = W2 x quant(act)   1152 -> 2304')
    print('   F   = y_1 + ... + y_8   (weights already inside act)\n')
    cache = {}
    for t in range(n):
        for k in range(8):
            y, d = _expert(top[t, k], uh[t], gam[t, k]); F_raw[t] += y
            if t == tok: info[k] = (top[t, k], gam[t, k], y, d)
    print('   "%s":' % pc[tok])
    for k, (e, gm, y, d) in info.items():
        print('     slot %d  expert %3d  weight %.2f   |g|max %5.2f  |u|max %5.2f   output rms %.3f' % (k, e, gm, np.abs(d['g']).max(), np.abs(d['u']).max(), np.sqrt((y ** 2).mean())))
    xq = info[0][3]['xq']; print('   4-bit input error for "%s": rms(quant - exact) / rms(exact) = %.3f' % (pc[tok], np.sqrt(((xq - uh[tok]) ** 2).mean() / (uh[tok] ** 2).mean())))
    F = _sconv(F_raw, T('model.llm.layers.0.mlp_sconv.weight')[:, 0, :]); A = S['A']; P1 = A + F
    S.update(F=F, P1=P1, B1=[S['x0']])
    print('\n13c  merge: sum 8 experts -> conv 4 taps (mlp_sconv) -> F [7,2304]')
    print('\nSTEP 14: residual update. Layer 0 is a block border:')
    print('   B = [ x0 ]        the embedding is closed and kept as block 0 for every later layer')
    print('   P = A + F         the new running partial. Layer 1 starts from (B, P).\n')
    rms = lambda v: np.sqrt((v ** 2).mean())
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    for t in range(n): print('   %6s   rms A %.3f   F %.3f   P %.3f    cos(P, x0) %+.3f' % (pc[t], rms(A[t]), rms(F[t]), rms(P1[t]), cos(P1[t], S['x0'][t])))
    e, gm, y, d = info[0]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    gg = np.linspace(-12, 12, 400); ax[0, 0].plot(gg, gg / (1 + np.exp(-gg)), '--', color='#BBBBBB', label='plain SwiGLU g*sig(g)')
    ax[0, 0].plot(gg, 4 * np.tanh(gg / 4) / (1 + np.exp(-gg)), color='#F58518', label='capped 4tanh(g/4)*sig(g)'); ax[0, 0].legend(fontsize=8); ax[0, 0].set_title('gate side: capped at 4'); ax[0, 0].set_xlabel('g')
    ax[0, 1].hist(d['g'], 60, color='#4C78A8', alpha=0.7, label='g'); ax[0, 1].hist(d['u'], 60, color='#E45756', alpha=0.6, label='u'); ax[0, 1].legend(); ax[0, 1].set_title('expert %d on "%s": gate and up values' % (e, pc[tok]))
    ax[0, 2].plot(d['act'], lw=0.5, color='#54A24B'); ax[0, 2].set_title('act [1152] (after SwiGLU x weight %.2f)' % gm)
    ax[1, 0].plot(uh[tok][:200], lw=0.8, label='exact'); ax[1, 0].plot(xq[:200], lw=0.8, label='4-bit'); ax[1, 0].legend(fontsize=8); ax[1, 0].set_title('input u^ vs its 4-bit copy (first 200)')
    ax[1, 1].bar(range(8), [np.sqrt((info[k][2] ** 2).mean()) for k in range(8)], color='#E45756'); ax[1, 1].set_xticks(range(8)); ax[1, 1].set_xticklabels(['e%d\n%.2f' % (info[k][0], info[k][1]) for k in range(8)], fontsize=8)
    ax[1, 1].set_title('each expert\'s output size (rms), label = weight')
    ax[1, 2].bar(np.arange(n) - 0.27, [rms(S['x0'][t]) for t in range(n)], 0.27, label='x0', color='#54A24B'); ax[1, 2].bar(np.arange(n), [rms(A[t]) for t in range(n)], 0.27, label='A', color='#F58518'); ax[1, 2].bar(np.arange(n) + 0.27, [rms(F[t]) for t in range(n)], 0.27, label='F', color='#E45756')
    ax[1, 2].set_xticks(range(n)); ax[1, 2].set_xticklabels(pc); ax[1, 2].legend(); ax[1, 2].set_title('sizes: x0 (block 0) vs A and F (P = A + F)')
    plt.tight_layout(); plt.show()
    print('\nNumbers are a numpy f32 reference (4-bit rounding ties approximate), not the bit-exact engine.')
    print('Layer 0 done. Next: layer 1 = depth mix over [x0, P] with attn_queries.0, then the same pipeline. Say next.')
