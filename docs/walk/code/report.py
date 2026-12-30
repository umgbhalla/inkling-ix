def full_report():
    pc = S['pieces']; ids = S['ids']; n = len(pc)
    print('FULL PASS: 48 layer visits + head, "%s". Running on CPU (~2 min with logit lens)...' % S['text'])
    lg = full_pass(lens=True, log=lambda *a: None)
    sm = lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True)))
    Pr = sm(lg)
    print('\n1) WHAT THE MODEL PREDICTS AFTER EACH TOKEN (next-token probabilities)')
    for t in range(n):
        top = np.argsort(-lg[t])[:5]; nx = ids[t + 1] if t + 1 < n else None
        act = '   actual next %-6s rank %4d  p %.3f' % (repr(TOK.decode([nx])), int((lg[t] > lg[t, nx]).sum()), Pr[t, nx]) if nx is not None else ''
        print('   %6s -> ' % pc[t] + '  '.join('%r %.2f' % (TOK.decode([int(i)]), Pr[t, i]) for i in top) + act)
    tags = [tg for tg, _ in S['lens']]; L = np.stack([sm(x) for _, x in S['lens']])     # [48, n, V]
    print('\n2) LOGIT LENS: apply the output head to the state after every visit. When does the right answer appear?')
    for t in range(n - 1):
        nx = ids[t + 1]; pr = L[:, t, nx]; first = next((tags[i] for i in range(48) if np.argmax(L[i, t]) == nx), 'never')
        print('   %6s -> %-8r  p after L5 %.2f | pass0 end %.2f | pass1 end %.2f | pass2 end %.2f | final %.2f   first top-1 at %s'
              % (pc[t], TOK.decode([nx]), pr[5], pr[17], pr[29], pr[41], Pr[t, nx], first))
    tr = S['trace']
    print('\n3) FINAL DEPTH MIX (output_query): which stored blocks the head reads, per token')
    names = ['x0 embed', 'B1 L0-5', 'B2 L6-11', 'B3 L12-17', 'P L18-23']
    for t in range(n): print('   %6s  ' % pc[t] + '  '.join('%s %.2f' % (nm, S['alpha_out'][i, t]) for i, nm in enumerate(names)))
    print('\n4) LOOP: what the cross-pass controllers do (mean over tokens and channels)')
    for d in tr:
        if 'ctrl' in d and d['l'] in (6, 11, 12, 17):
            c = d['ctrl']; print('   L%-2d pass %d   keep(attn) %.2f gain(attn) %+.3f   keep(mlp) %.2f gain(mlp) %+.3f   msg alpha on B3 %.2f'
                  % (d['l'], d['p'], c['attn']['keep'].mean(), c['attn']['gain'].mean(), c['mlp']['keep'].mean(), c['mlp']['gain'].mean(), d['alpha_msg_attn'][1].mean()))
    print('\n5) EXPERTS: same layer, different pass. Do the 3 passes pick the same experts? (token "%s")' % pc[min(5, n - 1)])
    t = min(5, n - 1)
    for l in (6, 11, 17):
        sets = [set(d['top'][t]) for d in tr if d['l'] == l]
        print('   L%-2d  pass0 %s   overlap p0-p1 %d/8  p1-p2 %d/8' % (l, sorted(sets[0]), len(sets[0] & sets[1]), len(sets[1] & sets[2])))
    fig, ax = plt.subplots(2, 2, figsize=(16, 9))
    M_ = np.array([[L[i, t, ids[t + 1]] for i in range(48)] for t in range(n - 1)])
    im = ax[0, 0].imshow(M_, aspect='auto', cmap='magma', vmin=0, vmax=1); ax[0, 0].set_yticks(range(n - 1)); ax[0, 0].set_yticklabels(['%s->%s' % (pc[t], pc[t + 1]) for t in range(n - 1)])
    for x in (5.5, 17.5, 29.5, 41.5): ax[0, 0].axvline(x, color='cyan', lw=0.8)
    ax[0, 0].set_xticks([2, 11, 23, 35, 44]); ax[0, 0].set_xticklabels(['prelude', 'pass 0', 'pass 1', 'pass 2', 'coda']); fig.colorbar(im, ax=ax[0, 0]); ax[0, 0].set_title('logit lens: p(correct next token) after each of 48 visits')
    ax[0, 1].imshow(S['alpha_out'].T, aspect='auto', cmap='Greens', vmin=0, vmax=1); ax[0, 1].set_xticks(range(5)); ax[0, 1].set_xticklabels(names, fontsize=8); ax[0, 1].set_yticks(range(n)); ax[0, 1].set_yticklabels(pc)
    for i in range(5):
        for t in range(n): ax[0, 1].text(i, t, '%.2f' % S['alpha_out'][i, t], ha='center', va='center', fontsize=8)
    ax[0, 1].set_title('final depth mix: which blocks the output head reads')
    sk = np.array([d['sink'].mean(0) for d in tr])     # [48, n]
    ax[1, 0].imshow(sk.T, aspect='auto', cmap='Reds', vmin=0, vmax=1); ax[1, 0].set_yticks(range(n)); ax[1, 0].set_yticklabels(pc); ax[1, 0].set_title('sink share per visit (mean over 24 heads): attention to "nothing"')
    for x in (5.5, 17.5, 29.5, 41.5): ax[1, 0].axvline(x, color='k', lw=0.6)
    ax[1, 0].set_xlabel('visit 0..47 (global visits: L5, L11 x3, L17 x3, L23)')
    rms = lambda v: np.sqrt((v ** 2).mean(-1)).mean()
    ax[1, 1].plot([rms(d['A']) for d in tr], label='rms A (attention out)'); ax[1, 1].plot([rms(d['F']) for d in tr], label='rms F (MoE out)')
    for x in (5.5, 17.5, 29.5, 41.5): ax[1, 1].axvline(x, color='grey', lw=0.6)
    ax[1, 1].set_yscale('log'); ax[1, 1].legend(); ax[1, 1].set_title('how much each visit writes'); ax[1, 1].set_xlabel('visit')
    plt.tight_layout(); plt.show()
