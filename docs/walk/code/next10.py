def _ar(srcs, q):
    X = np.stack(srcs)                                   # [N, T, H]
    r = 1 / np.sqrt((X ** 2).mean(-1) + 1e-6)            # [N, T]
    lg = (X @ (q / np.sqrt(X.shape[-1]))) * r            # [N, T]
    p = np.exp(lg - lg.max(0)); p /= p.sum(0)
    return np.einsum('nt,nth->th', p * r, X), p

def next10(tok=5):
    pc = S['pieces']; L = 'model.llm.layers.0.'; x0 = S['x0']; attn = S['attn']
    A = _sconv(attn, T(L + 'attn_sconv.weight')[:, 0, :]); S['A'] = A
    print('STEP 10: attn_sconv. Same 4-tap short conv as step 7, now on the 2304-wide attention output.')
    print('   A_t = ( w0*a[t-3] + w1*a[t-2] + w2*a[t-1] + w3*a[t] + a[t] ) / sqrt(5),  per channel, 2304 x 4 weights')
    print('   "%s": rms %.3f -> %.3f\n' % (pc[tok], np.sqrt((attn[tok] ** 2).mean()), np.sqrt((A[tok] ** 2).mean())))
    u, p = _ar([x0, A], T('model.llm.attn_res.mlp_queries.0')); S['u'] = u
    print('STEP 11: depth mix for the MLP input. Layer 0 is a block border, so the sources are kept SEPARATE:')
    print('   sources = [ x0 (the embedding) , A (layer 0 attention) ],  query = attn_res.mlp_queries.0 [2304]')
    print('   score_n = (rmsnorm(source_n) . query) / sqrt(2304);  alpha = softmax over the 2 sources')
    print('   u = alpha_x0 * rmsnorm(x0) + alpha_A * rmsnorm(A)')
    print('   NOTE: both sources are rms-normalized first, so A being 10x smaller does not matter here.\n')
    for t in range(len(pc)): print('   %6s   alpha x0 %.3f   alpha A %.3f   %s' % (pc[t], p[0, t], p[1, t], '#' * int(p[1, t] * 40)))
    uh = u / np.sqrt((u ** 2).mean(-1, keepdims=True) + 1e-6) * T(L + 'mlp_norm.weight'); S['uh'] = uh
    print('\n   then RMSNorm with mlp_norm.weight -> u_hat [7, 2304], the input to the experts.\n')
    z = uh @ T(L + 'mlp.gate.weight').T; b = T(L + 'mlp.gate.bias'); sg = 1 / (1 + np.exp(-z)); sel = sg + b
    top = np.argsort(-sel, -1)[:, :8]; gam = np.take_along_axis(sg, top, -1); gam = 8 * gam / gam.sum(-1, keepdims=True)
    S.update(top=top, gam=gam, zlog=z)
    print('STEP 12: router. Which 8 of the 128 experts handle this token?')
    print('   z = u_hat x gate.weight^T          [7,2304] x [2304,128] = [7,128]   (0.6 MFLOP/token)')
    print('   pick = sigmoid(z) + bias          bias = learned load-balancing offset, used ONLY for picking')
    print('   top 8 by pick;  weight_k = 8 * sigmoid(z_k) / sum of the 8 sigmoids   (bias NOT in the weight)\n')
    for t in range(len(pc)): print('   %6s  experts %s' % (pc[t], ' '.join('%3d(%.2f)' % (e, g) for e, g in zip(top[t], gam[t]))))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4), gridspec_kw={'width_ratios': [1, 2.2, 1.3]})
    ax[0].barh(range(len(pc)), p[0], color='#54A24B', label='x0'); ax[0].barh(range(len(pc)), p[1], left=p[0], color='#F58518', label='A (attention)')
    ax[0].set_yticks(range(len(pc))); ax[0].set_yticklabels(pc); ax[0].invert_yaxis(); ax[0].legend(fontsize=8); ax[0].set_title('step 11: alpha over the 2 sources')
    ax[1].bar(range(128), sel[tok], color='#BDBDBD'); ax[1].bar(top[tok], sel[tok, top[tok]], color='#E45756')
    ax[1].set_title('step 12: pick score of all 128 experts for "%s" (red = top 8)' % pc[tok]); ax[1].set_xlabel('expert')
    M = np.zeros((len(pc), 128)); [M.__setitem__((t, top[t]), gam[t]) for t in range(len(pc))]
    ax[2].imshow(M, aspect='auto', cmap='Reds', interpolation='nearest'); ax[2].set_yticks(range(len(pc))); ax[2].set_yticklabels(pc)
    ax[2].set_title('each token: 8 experts lit, weights sum 8'); ax[2].set_xlabel('expert')
    plt.tight_layout(); plt.show()
    print('\n7 tokens x 8 = 56 picks over %d different experts. Only those experts\' weights are read.' % len(np.unique(top)))
    print('Next (step 13): run the 8 experts (NVFP4 4-bit weights) and add up. Say next.')
