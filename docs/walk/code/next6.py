def next6(tok=1):
    h = S['h']; pieces = S['pieces']; P = 'model.llm.layers.0.attn.'
    mats = [('q (query)', 'wq_du', 24, 128), ('k (key)', 'wk_dv', 8, 128), ('v (value)', 'wv_dv', 8, 128),
            ('rel (position features)', 'wr_du', 24, 16), ('gate', 'gate_attn', 24, 128), ('sink', 'attn_sink_proj', 24, 1)]
    print('STEP 6: projections. Each token\'s h (2,304 numbers) is multiplied by 6 learned matrices.\n')
    print('   out = h x W^T        h: 7 x 2304,  W: rows x 2304   ->   out: 7 x rows\n')
    out = {}; total = 0
    for name, key, heads, dim in mats:
        W = T(P + key + '.weight'); y = h @ W.T; out[name.split()[0]] = y.reshape(len(pieces), heads, dim); total += W.size * 2
        print('   %-24s W %5d x 2304  ->  %d numbers per token = %2d heads x %3d   (%5.1f MB of weights)' % (name, W.shape[0], W.shape[0], heads, dim, W.size * 2 / 1e6))
    print('\n   all 6 together: %.1f MB of weights read to do this, for every token step' % (total / 1e6))
    print('\nWhat each one is for:')
    print('   q    what this token is looking for         (one per q head: 24)')
    print('   k    what this token offers to others       (only 8 heads: GQA)')
    print('   v    what it hands over if picked           (8 heads)')
    print('   rel  how this token cares about distance    (16 numbers per head)')
    print('   gate how much of the attention result to let through, per head and dim')
    print('   sink how much each head may attend to "nothing"')
    print('\nGQA: 24 query heads share 8 key/value heads. q heads 0,1,2 use kv head 0; 3,4,5 use kv head 1; ...')
    print('So k and v are 3x smaller than q: less memory to store for every past token.')
    fig = plt.figure(figsize=(15, 10)); gs = fig.add_gridspec(3, 3)
    names = ['q', 'k', 'v', 'rel', 'gate', 'sink']
    for i, n in enumerate(names):
        ax = fig.add_subplot(gs[i // 3, i % 3]); y = out[n][tok]
        lim = np.percentile(np.abs(y), 99) + 1e-9
        ax.imshow(y if y.shape[1] > 1 else y.T, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest')
        ax.set_title('%s for "%s": %s' % (n, pieces[tok], ' x '.join(map(str, y.shape)) if y.shape[1] > 1 else '24 heads'))
        ax.set_ylabel('head' if y.shape[1] > 1 else ''); ax.set_xlabel('dim' if y.shape[1] > 1 else 'head')
    ax = fig.add_subplot(gs[2, :]); ax.axis('off'); ax.set_xlim(0, 24); ax.set_ylim(0, 3)
    for j in range(24):
        ax.add_patch(plt.Rectangle((j + 0.05, 2.0), 0.9, 0.7, fc='#F58518', ec='black')); ax.text(j + 0.5, 2.35, 'q%d' % j, ha='center', va='center', fontsize=7)
    for j in range(8):
        ax.add_patch(plt.Rectangle((3 * j + 0.3, 0.3), 2.4, 0.7, fc='#4C78A8', ec='black')); ax.text(3 * j + 1.5, 0.65, 'k,v head %d' % j, ha='center', va='center', fontsize=8, color='white')
        for d in range(3): ax.annotate('', xy=(3 * j + 1.5, 1.0), xytext=(3 * j + d + 0.5, 2.0), arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.set_title('grouped-query attention: every 3 query heads share one key/value head')
    plt.tight_layout(); plt.show()
    S.update(proj=out)
    print('\nStill no token has looked at another. Next (step 7): the K/V short conv, where each')
    print("token's k and v are blended with the 3 tokens before it. That is the first mixing. Say next.")
    return out
