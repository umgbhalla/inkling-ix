def next9(tok=5, h=1):
    P = 'model.llm.layers.0.attn.'; pc = S['pieces']; n = len(pc); pr = S['proj']
    q, k, v, r = S['qh'], S['kh'], S['vh'], S['rh']
    bias = r @ T(P + 'rel_logits_proj.proj')                     # [n,24,1024]
    z = pr['sink'][..., 0]; g = pr['gate']
    sig = lambda x: 1 / (1 + np.exp(-x))
    C = np.full((24, n, n), -np.inf); B = np.zeros((24, n, n))
    for hh in range(24):
        for t in range(n):
            for j in range(t + 1):
                C[hh, t, j] = q[t, hh] @ k[j, hh // 3] / np.sqrt(128); B[hh, t, j] = bias[t, hh, t - j]
    Sc = C + B                                                   # -inf above diagonal = causal mask
    m = np.maximum(Sc.max(-1), z.T); e = np.exp(Sc - m[..., None]); es = np.exp(z.T - m)
    W = e / (e.sum(-1) + es)[..., None]; Wsink = es / (e.sum(-1) + es)    # softmax over real keys + sink slot
    O = np.einsum('htj,jhd->thd', W, v[:, np.arange(24) // 3])          # [n,24,128]
    A = O * sig(g)                                                       # gate
    out = A.reshape(n, 3072) @ T(P + 'wo_ud.weight').T                   # [n,2304]
    print('STEP 9: attention. Every token asks "which earlier tokens matter to me?" and pulls in their values.\n')
    print('For each of the 24 heads, for token t looking at earlier token j:')
    print('   1) content score  = q_t . k_j / sqrt(128)      (kv head = q head // 3: GQA)')
    print('   2) + rel bias      bias_t[distance t-j]')
    print('   3) future tokens (j > t) are forbidden: causal. The model must not see what comes next.')
    print('   4) softmax over the real tokens + the SINK slot (score z_t). Weights sum to 1.')
    print('   5) result = sum of weight_j x v_j                (128 numbers per head)')
    print('   6) x sigmoid(gate)                               per-number volume knob')
    print('   7) glue 24 heads -> 3072 numbers, x wo_ud (3072 -> 2304): back to the stream width.\n')
    print('Token "%s", head %d, attention weights:' % (pc[tok], h))
    for j in range(tok + 1): print('   %6s  %.3f  %s' % (pc[j], W[h, tok, j], '#' * int(W[h, tok, j] * 60)))
    print('   %6s  %.3f  %s' % ('SINK', Wsink[h, tok], '#' * int(Wsink[h, tok] * 60)))
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    def show(a, M, t, cm='coolwarm', sym=True):
        M = np.where(np.isfinite(M), M, np.nan); lim = np.nanmax(np.abs(M))
        a.imshow(M, cmap=cm, vmin=-lim if sym else 0, vmax=lim); a.set_xticks(range(n)); a.set_xticklabels(pc, rotation=60, fontsize=8)
        a.set_yticks(range(n)); a.set_yticklabels(pc, fontsize=8); a.set_title(t, fontsize=10); a.set_xlabel('looks at (key)'); a.set_ylabel('token (query)')
    show(ax[0], C[h], '1) content q.k (head %d)' % h)
    show(ax[1], B[h] + np.where(np.isfinite(C[h]), 0, np.nan), '2) rel bias by distance')
    show(ax[2], Sc[h], '3) sum; upper triangle = future, masked')
    show(ax[3], W[h], '4) softmax weights', 'Oranges', False)
    plt.tight_layout(); plt.show()
    fig, ax = plt.subplots(1, 2, figsize=(16, 3.6), gridspec_kw={'width_ratios': [3, 1]})
    for i, hh in enumerate(range(0, 24, 3)):
        M = np.c_[W[hh], Wsink[hh]]
        ax[0].imshow(M, cmap='Oranges', vmin=0, vmax=1, extent=(i * 9, i * 9 + 8, n, 0))
        ax[0].text(i * 9 + 4, -0.4, 'head %d' % hh, ha='center', fontsize=8)
    ax[0].set_xlim(0, 71); ax[0].set_yticks(np.arange(n) + 0.5); ax[0].set_yticklabels(pc, fontsize=8); ax[0].set_xticks([])
    ax[0].set_title('8 of 24 heads: each its own pattern (last column of each = SINK)', fontsize=10, pad=16)
    ax[1].bar(range(24), Wsink[:, tok], color='#E45756'); ax[1].set_title('share sent to sink, "%s"' % pc[tok], fontsize=10); ax[1].set_xlabel('head')
    plt.tight_layout(); plt.show()
    fig, ax = plt.subplots(3, 1, figsize=(16, 6), sharex=True)
    ax[0].plot(O[tok].reshape(-1), lw=0.5, color='#9E9E9E'); ax[0].set_title('5) attention result for "%s": 24 heads x 128 = 3072' % pc[tok])
    ax[1].plot(A[tok].reshape(-1), lw=0.5, color='#F58518'); ax[1].set_title('6) after the gate')
    for b in range(1, 24): ax[0].axvline(b * 128, color='k', lw=0.2); ax[1].axvline(b * 128, color='k', lw=0.2)
    ax[2].plot(out[tok], lw=0.5, color='#54A24B'); ax[2].set_title('7) after wo_ud: 2304 numbers, same width as x0. This is layer 0\'s attention output.')
    plt.tight_layout(); plt.show()
    S.update(attn=out, W=W, Wsink=Wsink)
    print('\n"%s": rms of attention output %.3f (x0 rms was %.3f).' % (pc[tok], np.sqrt((out[tok] ** 2).mean()), np.sqrt((S['x0'][tok] ** 2).mean())))
    print('Token 0 ("%s") can only look at itself (and the sink): nothing earlier exists.' % pc[0])
    print('\nNext (step 10): one more short conv on this 2304-wide output (attn_sconv), then it joins')
    print('the depth mix and goes into the MoE (the experts). Say next.')
