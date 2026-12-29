# murf / walk.py: one sentence through Inkling-2-Mini, one step at a time.
import numpy as np, matplotlib.pyplot as plt
from tokenizers import Tokenizer

TOK = Tokenizer.from_file(MODEL + '/tokenizer.json')
S = {}

def _rule(t): print('\n' + '-' * 70 + '\n' + t + '\n' + '-' * 70)

def step1(text='The cat sat on the mat.'):
    e = TOK.encode(text, add_special_tokens=False)
    pieces = [p.replace('\u0120', '_') for p in e.tokens]
    S.update(text=text, ids=e.ids, pieces=pieces)
    _rule('STEP 1a. Text -> pieces -> numbers')
    print(f'sentence: "{text}"\n')
    print('The tokenizer cuts the text into pieces it knows. "_" marks a space before the piece.')
    print('Each piece has a fixed number (its id) in a list of 200,058 pieces:\n')
    for p, i in zip(pieces, e.ids): print(f'   {p:>6}  ->  id {i}')
    print(f'\nSo the model never sees letters. It sees {len(e.ids)} numbers: {e.ids}')

    E = T('model.llm.embed.weight'); g = T('model.llm.embed_norm.weight')
    rows = np.array([E[i] for i in e.ids])
    rms = np.sqrt((rows ** 2).mean(axis=1) + 1e-6)
    x0 = rows / rms[:, None] * g
    S.update(rows=rows, x0=x0)
    _rule('STEP 1b. Each id picks one row of 2,304 numbers (the embedding)')
    print('The embedding table has one row per id. Row 151683 belongs to "_cat".')
    print('Each row is 2,304 numbers. The first 6 of each:\n')
    for p, r in zip(pieces, rows): print(f'   {p:>6}: ' + '  '.join(f'{v:+.4f}' for v in r[:6]) + '  ...')
    print('\nThese numbers were learned in training. Pieces used in similar ways got similar rows.')

    _rule('STEP 1c. RMSNorm: make every row the same size')
    print('RMSNorm divides each row by its typical size (root mean square) and multiplies each of')
    print('the 2,304 positions by a learned gain. In this checkpoint the rows already have size 1,')
    print('so the division changes almost nothing; the learned gain does the work:\n')
    print('   x0 = row / rms(row) * gain\n')
    for p, r, v in zip(pieces, rms, x0): print(f'   {p:>6}: rms {r:.4f}   ->  x0 starts ' + '  '.join(f'{u:+.3f}' for u in v[:4]))
    print('\nx0 is where the model starts: 7 tokens, each a list of 2,304 numbers.')

    fig, ax = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={'width_ratios': [3, 1]})
    lim = np.percentile(np.abs(x0), 99)
    ax[0].imshow(x0, aspect='auto', cmap='coolwarm', vmin=-lim, vmax=lim, interpolation='nearest')
    ax[0].set_yticks(range(len(pieces))); ax[0].set_yticklabels(pieces); ax[0].set_xlabel('the 2,304 positions of each vector')
    ax[0].set_title('x0: one row per token (red = positive, blue = negative)')
    U = x0 / np.linalg.norm(x0, axis=1, keepdims=True); C = U @ U.T
    ax[1].imshow(C, cmap='viridis', vmin=0, vmax=1)
    for a in range(len(pieces)):
        for b in range(len(pieces)): ax[1].text(b, a, f'{C[a, b]:.2f}', ha='center', va='center', fontsize=7, color='white' if C[a, b] < 0.6 else 'black')
    ax[1].set_xticks(range(len(pieces))); ax[1].set_xticklabels(pieces, rotation=45); ax[1].set_yticks(range(len(pieces))); ax[1].set_yticklabels(pieces)
    ax[1].set_title('how similar the tokens are (1 = same)')
    plt.tight_layout(); plt.show()
    print('Right plot: compare "The" with "_the", or "_cat" with "_mat". Nothing has looked at')
    print('other tokens yet: each token is still alone. Mixing between tokens starts in step 2 (attention).')
