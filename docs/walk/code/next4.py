def next4(text='The cat sat on the mat.', tok=1):
    e = TOK.encode(text, add_special_tokens=False); pieces = [p.replace('\u0120', '_') for p in e.tokens]
    E = T('model.llm.embed.weight'); g0 = T('model.llm.embed_norm.weight'); g1 = T('model.llm.layers.0.attn_norm.weight')
    X = np.array([E[i] for i in e.ids])
    x0 = X / np.sqrt((X ** 2).mean(1, keepdims=True) + 1e-6) * g0
    print('STEP 4: layer 0 input = the depth mix (alpha)')
    print('A layer normally builds its input as a weighted mix of everything saved so far:')
    print('   input = a0*x0 + a1*B1 + a2*B2 + ... + aP*P      (weights a come from a softmax)')
    print('At layer 0 nothing is saved except x0, so there is nothing to mix:')
    print('   input = x0          (7 x 2304, unchanged)\n')
    s = x0
    r = np.sqrt((s ** 2).mean(1) + 1e-6); h = s / r[:, None] * g1
    print('STEP 5: RMSNorm 1 (layer 0 has its own gain: layers.0.attn_norm.weight)')
    print('Same 5 steps as before, per token:  h = input / rms(input) * gain0\n')
    for p, v in zip(pieces, r): print('   %6s  rms of x0 = %.4f' % (p, v))
    print('\nx0 is no longer size 1 (the embedding gain changed it), so this time the division matters.')
    print('\nfirst 6 positions of "%s":' % pieces[tok])
    print('   x0       ', ' '.join('%+.3f' % v for v in s[tok, :6]))
    print('   / rms    ', ' '.join('%+.3f' % v for v in (s[tok] / r[tok])[:6]))
    print('   gain0    ', ' '.join('%+.3f' % v for v in g1[:6]))
    print('   h        ', ' '.join('%+.3f' % v for v in h[tok, :6]))
    fig, ax = plt.subplots(3, 1, figsize=(15, 9))
    ax[0].plot(g0, lw=0.5, label='embed_norm gain (step 3)'); ax[0].plot(g1, lw=0.5, label='layer 0 attn_norm gain (now)'); ax[0].legend(); ax[0].set_title('two different learned gains over the 2,304 positions')
    ax[1].plot(s[tok], lw=0.5, label='x0'); ax[1].plot(h[tok], lw=0.5, label='h = RMSNorm1(x0)'); ax[1].legend(); ax[1].set_title('token "%s": before and after RMSNorm 1' % pieces[tok])
    lim = np.percentile(np.abs(h), 99)
    ax[2].imshow(h, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest'); ax[2].set_yticks(range(len(pieces))); ax[2].set_yticklabels(pieces)
    ax[2].set_title('h: 7 x 2304, what the attention projections will read')
    plt.tight_layout(); plt.show()
    print('\nStill one token at a time. Next (step 6): h is multiplied by 6 weight matrices to get each')
    print("token's query, key, value, position features, gate and sink. Say next.")
    S.update(h=h, x0=x0, pieces=pieces)
    return h
