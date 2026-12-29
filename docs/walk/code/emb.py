def emb(text='The cat sat on the mat.'):
    e = TOK.encode(text, add_special_tokens=False)
    pieces = [p.replace('\u0120', '_') for p in e.tokens]
    E = T('model.llm.embed.weight')
    X = np.array([E[i] for i in e.ids])
    print(f'sentence: "{text}"')
    print(f'{len(pieces)} tokens: ' + '  '.join(f'{p}={i}' for p, i in zip(pieces, e.ids)))
    print(f'\nembedding matrix X: shape {X.shape}  ({X.shape[0]} tokens x {X.shape[1]} numbers each)\n')
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    for p, r in zip(pieces, X): print(f'{p:>6}  [' + ' '.join(f'{v:+.3f}' for v in r[:8]) + '  ...  ' + ' '.join(f'{v:+.3f}' for v in r[-3:]) + ']')
    lim = np.percentile(np.abs(X), 99)
    fig, ax = plt.subplots(figsize=(15, 0.45 * len(pieces) + 1.2))
    im = ax.imshow(X, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest')
    ax.set_yticks(range(len(pieces))); ax.set_yticklabels(pieces); ax.set_xlabel('column 0 .. 2303')
    ax.set_title(f'X = {X.shape[0]} x 2304   (red = positive, blue = negative)'); fig.colorbar(im, ax=ax, pad=0.01)
    plt.tight_layout(); plt.show()
    return X
