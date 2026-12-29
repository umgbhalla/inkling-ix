import matplotlib.colors as _mc
_C30, _S30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
def _p(x, y, z): return (x + z * _C30, y + z * _S30)
def _box(ax, x, y, w, h, d, c):
    base = np.array(_mc.to_rgb(c))
    f = [_p(x, y, 0), _p(x + w, y, 0), _p(x + w, y + h, 0), _p(x, y + h, 0)]
    t = [_p(x, y + h, 0), _p(x + w, y + h, 0), _p(x + w, y + h, d), _p(x, y + h, d)]
    s = [_p(x + w, y, 0), _p(x + w, y, d), _p(x + w, y + h, d), _p(x + w, y + h, 0)]
    for poly, k in ((s, 0.6), (t, 1.0), (f, 0.82)): ax.add_patch(plt.Polygon(poly, fc=np.clip(base * k, 0, 1), ec='black', lw=0.6))
def _sz(n): return 0.35 + 0.42 * np.log2(n)
def _mat(ax, x, rows, cols, c, name, depth=1, dl=''):
    # matrix rows x cols drawn as a slab: height = rows, width = cols, depth = batch of heads
    w, h, d = _sz(cols), _sz(rows), (0.15 if depth == 1 else 0.11 * np.sqrt(depth) * 3)
    y = 2.2 - h / 2; _box(ax, x, y, w, h, d, c)
    ax.text(x + w / 2, y - 0.18, '%s' % cols, ha='center', va='top', fontsize=8)
    ax.text(x - 0.08, y + h / 2, '%s' % rows, ha='right', va='center', fontsize=8)
    if depth > 1: ax.text(*_p(x + w + 0.05, y + h, d * 0.6), ' x%d %s' % (depth, dl), fontsize=8, color='#444444')
    ax.text(x + w / 2, y + h + d * _S30 + 0.2, name, ha='center', fontsize=9, family='monospace', weight='bold')
    return x + w + d * _C30
def _op(ax, x, s): ax.text(x + 0.25, 2.2, s, ha='center', va='center', fontsize=17, weight='bold'); return x + 0.5

def _stage(ax, x, title, items, note, flops, crit=False):
    x0 = x
    for it in items:
        if isinstance(it, str): x = _op(ax, x + 0.05, it) + 0.3
        else: x = _mat(ax, x + 0.15, *it) + 0.1
    cx = (x0 + x) / 2
    ax.text(cx, 6.2, title, ha='center', fontsize=11.5, weight='bold', color='#E45756' if crit else 'black')
    ax.text(cx, -1.4, note, ha='center', va='top', fontsize=8.5)
    ax.text(cx, -3.0, flops, ha='center', va='top', fontsize=9, color='#E45756' if crit else '#555555', weight='bold' if crit else 'normal')
    ax.plot([x + 0.25, x + 0.25], [-3.8, 6.5], color='#DDDDDD', lw=0.8)
    return x + 0.5

def iso2():
    G, O, B, R, P, Y, K = '#54A24B', '#F58518', '#4C78A8', '#E45756', '#B279A2', '#EECA3B', '#9E9E9E'
    fig, axs = plt.subplots(2, 1, figsize=(30, 15)); 
    for a in axs: a.set_aspect('equal'); a.axis('off')
    ax = axs[0]; x = 0
    x = _stage(ax, x, '3-5 embed, norm, mix', [(7, 2304, G, 'h')], 'row lookup, divide by rms,\nx gain. layer 0: one source', '~0 (elementwise)')
    x = _stage(ax, x, '6 projections (6 matmuls fused)', [(7, 2304, G, 'h'), 'x', (2304, 8600, B, 'W_q|k|v|r|g|z'), '=', (7, 8600, B, 'q k v r g z')],
               '8600 = 3072 q + 1024 k + 1024 v\n+ 384 r + 3072 gate + 24 sink', '2 x 2304 x 8600\n= 39.6 MFLOP / token\n39.6 MB weights', True)
    x = _stage(ax, x, '7 K/V conv', [(7, 1024, R, 'k'), '*', (4, 1024, R, 'w taps')], 'each channel: 4 taps\nover t-3..t, + self, /sqrt5', '2 x 4 x 2048\n= 16 kFLOP')
    x = _stage(ax, x, '8 clips', [(7, 3072, B, 'q^')], 'scale, cap length\nq,k <= 22.6, r <= 8', '~0')
    ax.set_xlim(-1, x); ax.set_ylim(-4, 7); ax.set_title('Layer 0, part 1: into attention    (slab: height = rows, width = columns, both log scale; numbers on edges)', fontsize=13)
    ax = axs[1]; x = 0
    x = _stage(ax, x, '9a scores (per head)', [(7, 128, B, 'q^', 24, 'heads'), 'x', (128, 7, R, 'k^T', 8, 'kv'), '=', (7, 7, O, 'scores', 24, 'heads')],
               'GQA: 3 q heads share one k\n+ rel bias, causal mask,\nsoftmax with SINK', '2 x 24 x 128 x T,  T=7: 43 kFLOP/token\nlocal layer: T capped at 1024 -> max 6.3 MFLOP\nglobal layer at T=1M: 6.1 GFLOP')
    x = _stage(ax, x, '9b weighted v', [(7, 7, O, 'weights', 24, 'heads'), 'x', (7, 128, P, 'v^', 8, 'kv'), '=', (7, 128, O, 'O', 24, 'heads')],
               'then x sigmoid(gate)\nper number', '2 x 24 x 128 x T\n(same as 9a)')
    x = _stage(ax, x, '9c output proj', [(7, 3072, O, 'O gated'), 'x', (3072, 2304, G, 'wo_ud'), '=', (7, 2304, G, 'attn')], '24 heads glued: 3072\nback to 2304', '2 x 3072 x 2304\n= 14.2 MFLOP / token\n14.2 MB weights', True)
    x = _stage(ax, x, '10 attn conv', [(7, 2304, G, 'A')], '4-tap conv\n(attn_sconv)', '37 kFLOP')
    x = _stage(ax, x, '11 depth mix', [(2, 2304, K, '[x0, A]'), 'x', (2304, 1, K, 'query'), '=', (2, 1, K, 'alpha')], 'softmax over 2 sources\nu = mix, then RMSNorm', '~10 kFLOP')
    x = _stage(ax, x, '12 router', [(7, 2304, G, 'u^'), 'x', (2304, 128, R, 'gate W'), '=', (7, 128, R, 'z')], 'sigmoid + bias -> top 8\nweights 8*sig/sum', '2 x 2304 x 128\n= 0.6 MFLOP / token')
    ax.set_xlim(-1, x); ax.set_ylim(-4, 7); ax.set_title('Layer 0, part 2: attention, mix, router    (stacked slabs = one matrix per head)', fontsize=13)
    plt.tight_layout(); plt.show()
    print('Red = weight matmuls, the cost at batch 1. Scores grow with text length T; everything else per token is fixed.')
