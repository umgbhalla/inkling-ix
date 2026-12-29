from matplotlib.patches import FancyBboxPatch, Circle
DONE, NEXT, LATER = '#B7E4C7', '#F58518', '#EEEEEE'

def _b(ax, x, y, w, h, t, fc, fs=9, bold=False, ec='black', lw=1.2, tc='black'):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=lw))
    ax.text(x, y, t, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', color=tc)

def _a(ax, x1, y1, x2, y2, c='black', lw=1.3):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=c, lw=lw))

def progress():
    fig, ax = plt.subplots(figsize=(13, 16)); ax.set_xlim(0, 13); ax.set_ylim(0, 22); ax.axis('off')
    ax.text(6.5, 21.5, 'Inkling 2 Mini: where we are', ha='center', fontsize=20, color=NEXT, weight='bold')
    ax.text(6.5, 21.0, '"The cat sat on the mat."  ->  7 tokens', ha='center', fontsize=11)
    ax.add_patch(FancyBboxPatch((3.3, 0.9), 5.4, 19.6, boxstyle='round,pad=0.05,rounding_size=0.4', fc='#E0E0E0', ec='black', lw=1.5))
    # done
    _b(ax, 6, 0.4, 4.2, 0.5, 'Sample input text', DONE, 9)
    _b(ax, 6, 1.4, 4.2, 0.55, 'Tokenized text  ✓\n371 151683 152377 149894 149876 151131 13', DONE, 8)
    _b(ax, 6, 2.4, 4.2, 0.55, 'Token embedding layer  ✓\nX = 7 x 2304 (rows of the table)', DONE, 8)
    _b(ax, 6, 3.4, 4.2, 0.55, 'Embedding RMSNorm  ✓\nx0 = X / rms * gain   (7 x 2304)', DONE, 8)
    for y in (0.65, 1.68, 2.68): _a(ax, 6, y, 6, y + 0.44)
    # layer 0 expanded
    ax.add_patch(FancyBboxPatch((3.7, 4.2), 4.6, 7.6, boxstyle='round,pad=0.05,rounding_size=0.3', fc='#FAD7B5', ec=NEXT, lw=2.5))
    ax.text(6, 11.55, 'LAYER 0  (first of "layers before the loop")', ha='center', fontsize=9, weight='bold')
    seq = [('alpha mix  =  x0 itself\n(no saved blocks yet)', NEXT), ('RMSNorm 1  (layer 0 gain)', NEXT),
           ('projections: q 3072, k 1024, v 1024,\nrel 384, gate 3072, sink 24', LATER), ('K/V short conv + clips', LATER),
           ('gated GQA attention\nlocal window: tokens see earlier tokens', '#555555'), ('short conv k=4, then + into P', LATER),
           ('alpha mix -> RMSNorm 2', LATER), ('MoE: router -> 8 of 128 experts', '#BDBDBD'), ('short conv k=4, then + into P', LATER)]
    ys = np.linspace(4.6, 11.0, len(seq))
    for (t, c), y in zip(seq, ys):
        _b(ax, 6, y, 4.2, 0.52, t, c, 8, bold=(c == NEXT), tc='white' if c in ('#555555',) else 'black')
    for y1, y2 in zip(ys[:-1], ys[1:]): _a(ax, 6, y1 + 0.27, 6, y2 - 0.27)
    _a(ax, 6, 3.68, 6, ys[0] - 0.27, NEXT, 2)
    ax.text(8.5, ys[0] + 0.3, '<- NEXT', color=NEXT, fontsize=12, weight='bold'); ax.text(8.5, ys[1], '<- then this', color=NEXT, fontsize=10)
    # later
    later = [(12.6, 'Layers 1-5  (rest of "before the loop")'), (14.0, 'Layers 6-17   x3 passes\npasses 2-3 get gated messages'), (15.6, 'Layers 18-23  (after the loop)'),
             (16.8, 'Final Block AttnRes  (mix x0, B1..B4)'), (17.8, 'Final RMSNorm'), (18.8, 'Linear output layer  (unembed)'), (19.8, 'Logit softcap 30')]
    prev = 11.8
    for y, t in later:
        _b(ax, 6, y, 4.2, 0.62 if '\n' in t else 0.5, t, LATER, 8); _a(ax, 6, prev, 6, y - 0.32); prev = y + 0.32
    # depth sources
    _b(ax, 1.6, 9.0, 2.6, 0.5, 'Depth sources', 'white', 10, True)
    _b(ax, 1.6, 8.3, 2.6, 0.5, 'Token embeddings x0  ✓', DONE, 8)
    _b(ax, 1.6, 7.6, 2.6, 0.5, 'Earlier block sums\n(empty at layer 0)', LATER, 8)
    _a(ax, 2.9, 8.3, 3.85, ys[0], DONE, 1.8)
    # right notes
    notes = ['DONE so far (per token, no mixing):', ' 1 text -> 7 ids', ' 2 ids -> 7 rows of 2304 (X)', ' 3 RMSNorm -> x0 (7 x 2304)', '',
             'NEXT (still per token):', ' 4 layer 0 input = x0 (nothing to mix', '   yet: the saved list holds only x0)', ' 5 RMSNorm 1 with layer 0 gain',
             ' 6 projections: 24 q heads, 8 kv heads', '', 'FIRST MIXING BETWEEN TOKENS:', ' 7 short conv on k, v (last 4 tokens)', ' 8 attention: each token looks back']
    for i, t in enumerate(notes): ax.text(8.9, 10.4 - i * 0.36, t, fontsize=8.5, weight='bold' if t.endswith(':') else 'normal', color=NEXT if t.startswith('NEXT') else 'black')
    for i, (c, t) in enumerate(((DONE, 'done'), (NEXT, 'next'), (LATER, 'later'))):
        ax.add_patch(plt.Rectangle((9.0 + i * 1.3, 1.0), 0.3, 0.3, fc=c, ec='black')); ax.text(9.4 + i * 1.3, 1.15, t, va='center', fontsize=9)
    plt.show()
    print('NEXT, step 4-5: layer 0 takes x0 as its input (the depth mix has only x0 to choose from),')
    print('then RMSNorm 1: the same 5 steps as before, but with layer 0\'s own gain. Still one token at a time.')
    print('Type next4() when ready.')
