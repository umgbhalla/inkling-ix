def _sconv(x, w):
    # local static conv: y_t = (sum_{tau=0..3} w[c,tau] * x_{t-3+tau} + x_t) / sqrt(5); tokens before the start are 0
    n = x.shape[0]; pad = np.vstack([np.zeros((3, x.shape[1])), x]); y = np.zeros_like(x)
    for t in range(n):
        y[t] = (sum(w[:, tau] * pad[t + tau] for tau in range(4)) + x[t]) / np.sqrt(5)
    return y

def next7(tok=5):
    pieces = S['pieces']; pr = S['proj']; P = 'model.llm.layers.0.attn.'
    k = pr['k'].reshape(len(pieces), -1); v = pr['v'].reshape(len(pieces), -1)
    wk = T(P + 'k_sconv.weight')[:, 0, :]; wv = T(P + 'v_sconv.weight')[:, 0, :]
    kc = _sconv(k, wk); vc = _sconv(v, wv)
    c = int(np.argmax(np.abs(wk[:, :3]).sum(1)))
    print('STEP 7: K/V short convolution: the FIRST time tokens mix')
    print('Every one of the 1,024 key channels has its own 4 learned weights (k_sconv.weight: 1024 x 4).')
    print('Each token\'s new key = weighted sum of the SAME channel in itself and the 3 tokens before it,')
    print('plus the token itself once more, divided by sqrt(5):\n')
    print('   k_new[t] = ( w0*k[t-3] + w1*k[t-2] + w2*k[t-1] + w3*k[t] + k[t] ) / sqrt(5)\n')
    print('Values get the same treatment with their own weights (v_sconv.weight). Queries do NOT.')
    print('Before the first token there is nothing, so those slots count as 0.\n')
    print('Worked example: token "%s", key channel %d (a channel with large weights):' % (pieces[tok], c))
    names = [pieces[t] if t >= 0 else '(none)' for t in range(tok - 3, tok + 1)]
    vals = [k[t, c] if t >= 0 else 0.0 for t in range(tok - 3, tok + 1)]
    for nm, val, wt in zip(names, vals, wk[c]): print('   %8s   k = %+.3f   x  w = %+.3f   = %+.4f' % (nm, val, wt, val * wt))
    tot = sum(a * b for a, b in zip(vals, wk[c]))
    print('   %8s   k = %+.3f   (added once more, the "residual")' % (pieces[tok], k[tok, c]))
    print('   sum = %+.4f + %+.4f = %+.4f,  / sqrt(5) = %+.4f   <- new key value' % (tot, k[tok, c], tot + k[tok, c], (tot + k[tok, c]) / np.sqrt(5)))
    fig = plt.figure(figsize=(15, 10)); gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[0, :]); ax.axis('off'); ax.set_xlim(0, 8); ax.set_ylim(0, 2.2)
    for t, p in enumerate(pieces):
        on = tok - 3 <= t <= tok
        ax.add_patch(plt.Rectangle((t + 0.6, 1.3), 0.8, 0.6, fc='#F58518' if t == tok else ('#FAD7B5' if on else '#EEEEEE'), ec='black'))
        ax.text(t + 1.0, 1.6, p, ha='center', va='center', fontsize=10)
        if on: ax.annotate('', xy=(tok + 1.0, 0.55), xytext=(t + 1.0, 1.3), arrowprops=dict(arrowstyle='->', lw=1.2))
    ax.add_patch(plt.Rectangle((tok + 0.6, 0.0), 0.8, 0.5, fc='#54A24B', ec='black')); ax.text(tok + 1.0, 0.25, 'new k', ha='center', va='center', fontsize=9)
    ax.set_title('the window: each token\'s key/value is blended with the 3 tokens before it (orange = current)')
    ax = fig.add_subplot(gs[1, 0]); ax.plot(wk[:, 0], lw=0.4, label='w0 (3 back)'); ax.plot(wk[:, 1], lw=0.4, label='w1 (2 back)'); ax.plot(wk[:, 2], lw=0.4, label='w2 (1 back)'); ax.plot(wk[:, 3], lw=0.4, label='w3 (self)')
    ax.legend(fontsize=7); ax.set_title('the 4 learned weights for each of the 1,024 key channels'); ax.set_xlabel('channel')
    ax = fig.add_subplot(gs[1, 1]); ax.bar(range(4), np.abs(wk).mean(0), color=['#BDBDBD', '#9E9E9E', '#757575', '#F58518'])
    ax.set_xticks(range(4)); ax.set_xticklabels(['3 back', '2 back', '1 back', 'self']); ax.set_title('average size of each weight: how far back the keys reach')
    for j, (M, t) in enumerate(((k, 'k before conv (7 x 1024)'), (kc, 'k after conv (7 x 1024)'))):
        ax = fig.add_subplot(gs[2, j]); lim = np.percentile(np.abs(k), 99)
        ax.imshow(M, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest'); ax.set_yticks(range(len(pieces))); ax.set_yticklabels(pieces); ax.set_title(t)
    plt.tight_layout(); plt.show()
    S.update(kc=kc, vc=vc)
    print('\nNow "_mat"\'s key carries a bit of "_the", "_on" and "_sat". Next (step 8): clip q and k to a')
    print('maximum length and normalize v, so attention scores cannot explode. Say next.')
    return kc, vc
