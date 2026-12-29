def rmsnorm_demo(X, tok=1):
    e = TOK.encode(S.get('text', 'The cat sat on the mat.'), add_special_tokens=False)
    pieces = [p.replace('\u0120', '_') for p in e.tokens]
    g = T('model.llm.embed_norm.weight')
    r = X[tok]; name = pieces[tok]
    sq = r ** 2; ms = sq.mean(); rms = np.sqrt(ms + 1e-6); n = r / rms; y = n * g
    print('STEP 2: embedding RMSNorm   (X -> x0)')
    print('Done for each token on its own. Here for token "%s" (row %d of X):\n' % (name, tok))
    print('  a) square every one of the 2,304 numbers')
    print('  b) average them                         mean(row^2) = %.5f' % ms)
    print('  c) square root (+ 1e-6 for safety)      rms         = %.5f' % rms)
    print('  d) divide the row by rms                -> every row now has rms exactly 1')
    print('  e) multiply position i by gain[i]       gain = learned 2,304 numbers, same for all tokens')
    print('\n  x0[i] = row[i] / rms * gain[i]\n')
    print('first 6 positions:')
    print('   row  ', ' '.join('%+.3f' % v for v in r[:6]))
    print('   /rms ', ' '.join('%+.3f' % v for v in n[:6]))
    print('   gain ', ' '.join('%+.3f' % v for v in g[:6]))
    print('   x0   ', ' '.join('%+.3f' % v for v in y[:6]))
    fig, ax = plt.subplots(5, 1, figsize=(15, 10), sharex=True)
    ax[0].plot(r, lw=0.5, color='#4C78A8'); ax[0].set_title('a) row of X for "%s": 2,304 numbers' % name)
    ax[1].plot(sq, lw=0.5, color='#9E9E9E'); ax[1].axhline(ms, color='#E45756'); ax[1].set_title('b) squared, red line = mean = %.4f  ->  rms = sqrt(mean) = %.4f' % (ms, rms))
    ax[2].plot(n, lw=0.5, color='#4C78A8'); ax[2].set_title('d) divided by rms (here rms is ~1, so almost the same: the checkpoint stores rows already normalized)')
    ax[3].plot(g, lw=0.5, color='#F58518'); ax[3].axhline(1, color='black', lw=0.5, ls=':'); ax[3].set_title('e) learned gain per position (embed_norm.weight), dotted = 1')
    ax[4].plot(y, lw=0.5, color='#54A24B'); ax[4].set_title('x0 = (row / rms) * gain   <- this is what layer 0 receives')
    ax[4].set_xlabel('position 0 .. 2303'); plt.tight_layout(); plt.show()
    rms_all = np.sqrt((X ** 2).mean(axis=1) + 1e-6); x0 = X / rms_all[:, None] * g
    lim = np.percentile(np.abs(np.r_[X, x0]), 99)
    fig, ax = plt.subplots(1, 2, figsize=(15, 3.2))
    for a, M, t in ((ax[0], X, 'X (7 x 2304), before'), (ax[1], x0, 'x0 (7 x 2304), after RMSNorm')):
        a.imshow(M, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest'); a.set_yticks(range(len(pieces))); a.set_yticklabels(pieces); a.set_title(t)
    plt.tight_layout(); plt.show()
    print('Every token goes through the same 5 steps with the same gain. Tokens still do not see each other.')
    print('x0 is now kept for the whole pass: it is the first entry in the list every later layer can read.')
    return x0
