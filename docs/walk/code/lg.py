def local_global():
    print('LOCAL vs GLOBAL layers: the only difference is HOW FAR BACK attention may look.\n')
    print('  local layer : a token sees only the last 1,024 tokens (itself included). Older ones are invisible.')
    print('  global layer: a token sees EVERY earlier token, back to the very first.\n')
    print('Pattern: in every block of 6 layers, 5 are local and the 6th is global (the diagram\'s')
    print('"5 local layers, then 1 global layer"). Global = layers 5, 11, 17, 23.')
    print('Layers 11 and 17 sit in the loop, so they run 3 times: 8 of the 48 visits are global.\n')
    fig, ax = plt.subplots(figsize=(15, 1.8))
    for l in range(24):
        g = l in GLOBAL; ax.add_patch(plt.Rectangle((l, 0), 0.92, 1, fc='#555555' if g else '#FAD7B5', ec='black'))
        ax.text(l + 0.46, 0.5, str(l), ha='center', va='center', color='white' if g else 'black', fontsize=10)
    for b in (6, 12, 18): ax.axvline(b - 0.04, color='#F58518', lw=3)
    ax.set_xlim(0, 24); ax.set_ylim(0, 1); ax.axis('off'); ax.set_title('the 24 layers: light = local (window 1,024), dark = global (all tokens); orange lines = block borders')
    plt.tight_layout(); plt.show()
    n, W = 3000, 1024; i = np.arange(n)[:, None]; j = np.arange(n)[None, :]
    loc = (j <= i) & (i - j < W); glo = j <= i
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for a, m, t in ((ax[0], loc, 'LOCAL: each row (a token) sees a band of 1,024'), (ax[1], glo, 'GLOBAL: each row sees everything before it')):
        a.imshow(m, cmap='Oranges', interpolation='nearest'); a.set_title(t); a.set_xlabel('key: the token being looked at'); a.set_ylabel('query: the token looking')
    ax[0].annotate('token 2,999 cannot\nsee tokens 0..1,975', xy=(900, 2999), xytext=(150, 2300), arrowprops=dict(arrowstyle='->'), fontsize=10)
    plt.suptitle('a 3,000-token text: who can see whom (orange = visible)'); plt.tight_layout(); plt.show()
    print('Why mix both: local layers are cheap. Their memory and work stop growing after 1,024 tokens.')
    print('Global layers carry information across the whole text, so nothing far back is lost:')
    print('a fact at token 10 reaches token 900,000 through layer 5, 11, 17 or 23.\n')
    ctx = np.array([1e3, 4e3, 16e3, 64e3, 256e3, 1e6])
    per = 2 * 8 * 128 * 2                              # k + v, 8 kv heads x 128, bf16 = 4 KiB per token per visit
    kv_g = 8 * per * ctx                               # 8 global visits keep every token
    kv_l = 40 * per * np.minimum(ctx, 1024)            # 40 local visits keep at most 1,024 tokens
    kv_all = 48 * per * ctx                            # if all 48 visits were global
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(ctx, (kv_g + kv_l) / 2 ** 30, 'o-', color='#F58518', label='Inkling: 40 local + 8 global visits')
    ax.plot(ctx, kv_all / 2 ** 30, 's--', color='#555555', label='if all 48 visits were global')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('text length in tokens'); ax.set_ylabel('KV memory (GiB)'); ax.legend()
    ax.set_title('memory to remember the text (keys + values)'); plt.tight_layout(); plt.show()
    print('At 1M tokens: about %.0f GiB with this design, about %.0f GiB if every visit were global.' % ((kv_g + kv_l)[-1] / 2 ** 30, kv_all[-1] / 2 ** 30))
