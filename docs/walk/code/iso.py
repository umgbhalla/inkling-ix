import matplotlib.patches as mpatches
_C30, _S30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
def _p(x, y, z): return (x + z * _C30, y + z * _S30)
def _box(ax, x, y, w, h, d, c, alpha=1.0):
    # w along x, h up, d into depth (isometric)
    f = [_p(x, y, 0), _p(x + w, y, 0), _p(x + w, y + h, 0), _p(x, y + h, 0)]
    t = [_p(x, y + h, 0), _p(x + w, y + h, 0), _p(x + w, y + h, d), _p(x, y + h, d)]
    s = [_p(x + w, y, 0), _p(x + w, y, d), _p(x + w, y + h, d), _p(x + w, y + h, 0)]
    import matplotlib.colors as mc
    base = np.array(mc.to_rgb(c))
    for poly, k in ((s, 0.65), (t, 1.0), (f, 0.85)):
        ax.add_patch(plt.Polygon(poly, fc=np.clip(base * k + (1 - k) * 0.15, 0, 1), ec='black', lw=0.6, alpha=alpha))
def _dim(D): return 0.6 + 1.1 * np.log2(D / 16 + 1) / np.log2(200 + 1) * 4   # height from width D

def iso():
    fig, ax = plt.subplots(figsize=(30, 11)); ax.set_aspect('equal'); ax.axis('off')
    T = 7; dT = 0.13 * T
    G, O, B, R, P, Y = '#54A24B', '#F58518', '#4C78A8', '#E45756', '#B279A2', '#EECA3B'
    stages = [
        # (label, shape text, [(w,h,d,color,sublabel)], note, compute)
        ('1 text', '"The cat sat\non the mat."', [], 'raw string, 23 chars', '-'),
        ('2 tokenize', 'ids [7]', [(0.25, 0.25, dT, '#BDBDBD', '')], 'The _cat _sat _on\n_the _mat .\n_cat = id 151683', 'CPU, ~0'),
        ('3 embed lookup', 'X [7, 2304]', [(0.35, _dim(2304), dT, G, '')], 'copy 7 rows of the\n201,024 x 2304 table\n(0.926 GB, 4.6 KB used)', 'read 7 x 4.6 KB'),
        ('4 RMSNorm', 'x0 [7, 2304]', [(0.35, _dim(2304), dT, G, '')], 'divide by rms, x gain\n_cat rms 1.00 -> 1.03\n(could be pre-folded)', '~5 flop/num'),
        ('5 depth mix + norm', 'h [7, 2304]', [(0.35, _dim(2304), dT, G, '')], 'layer 0: one source (x0)\nso alpha = 1, then\nRMSNorm attn_norm', '~5 flop/num'),
        ('6 projections', 'q k v r gate sink', [(0.35, _dim(3072), dT, B, 'q 24x128'), (0.35, _dim(1024), dT, R, 'k 8x128'), (0.35, _dim(1024), dT, P, 'v 8x128'),
                                                (0.35, _dim(384), dT, Y, 'r 24x16'), (0.35, _dim(3072), dT, O, 'g 24x128'), (0.35, 0.3, dT, '#9E9E9E', 'z 24')],
         '6 matmuls from h\n2304 -> 8600 numbers\nweights 39.6 MB', 'CRITICAL\n39.6 MFLOP/token\n39.6 MB read'),
        ('7 K/V short conv', 'k, v [7, 1024]', [(0.35, _dim(1024), dT, R, 'k'), (0.35, _dim(1024), dT, P, 'v')], 'k_t = (w.k[t-3..t] + k_t)/sqrt5\nfirst token mixing\n_mat ch354: 0.53 -> 3.28', '~10 flop/num'),
        ('8 clips', 'q^ k^ v^ r^', [(0.35, _dim(3072), dT, B, 'q<=22.6'), (0.35, _dim(1024), dT, R, 'k<=22.6'), (0.35, _dim(1024), dT, P, 'v rms=1'), (0.35, _dim(384), dT, Y, 'r<=8')],
         'cap vector length\nq,k: 0 clipped\nr: 117/168 clipped', '~3 flop/num'),
        ('9a scores+softmax', '[24 heads, 7, 7+sink]', [(dT, dT, 1.2, O, '')], 'q.k/sqrt128 + rel bias\ncausal mask, + SINK\n_mat h1: _the .16, sink .56', 'grows with length:\n24 x T x 128 x 2\nper token'),
        ('9b weighted v, gate', 'O [7, 24x128]', [(0.35, _dim(3072), dT, O, '')], 'sum w_j v_j per head\nx sigmoid(gate)\nmostly 0.1-0.25', '~2 flop/num'),
        ('9c wo_ud', 'attn [7, 2304]', [(0.35, _dim(2304), dT, G, '')], '3072 -> 2304\nback to stream width\n_mat rms 0.10 (x0 1.06)', 'CRITICAL\n14.2 MFLOP/token\n14.2 MB read'),
    ]
    x = 0; y0 = 0; tops = []
    for i, (lab, shp, boxes, note, comp) in enumerate(stages):
        crit = 'CRITICAL' in comp
        bw = sum(b[0] + 0.2 + b[2] * _C30 * 0.55 for b in boxes) + (boxes[-1][2] * _C30 * 0.45 if boxes else 1.6)
        pad = max(0, 2.7 - bw) / 2; x += pad
        if not boxes:
            ax.text(x + 0.6, y0 + 1.5, shp, ha='center', va='center', fontsize=12, family='serif', bbox=dict(fc='white', ec='black'))
            wtot = 1.6
        else:
            xx = x
            for (w, h, d, c, sl) in boxes:
                _box(ax, xx, y0, w, h, d, c)
                if sl: ax.text(xx + w / 2, y0 - 0.25, sl, ha='center', va='top', fontsize=8, rotation=90)
                xx += w + 0.2 + d * _C30 * 0.55
            wtot = xx - x + d * _C30 * 0.45
        cx = x + wtot / 2
        ax.text(cx, 6.7, lab, ha='center', fontsize=13, weight='bold', color=R if crit else 'black')
        if boxes: ax.text(cx, 6.2, shp, ha='center', fontsize=10, family='monospace')
        ax.text(cx, -2.0, note, ha='center', va='top', fontsize=9.5)
        ax.text(cx, -4.3, comp, ha='center', va='top', fontsize=9.5, color=R if crit else '#555555', weight='bold' if crit else 'normal')
        if i < len(stages) - 1: ax.annotate('', xy=(x + wtot + 0.55, 2.0), xytext=(x + wtot + 0.05, 2.0), arrowprops=dict(arrowstyle='-|>', lw=1.5)) if False else ax.annotate('', xy=(x + wtot + pad + 0.55, 2.0), xytext=(x + wtot + pad * 0.3 + 0.05, 2.0), arrowprops=dict(arrowstyle='-|>', lw=1.5))
        x += wtot + 0.75 + pad
    ax.axhline(-1.75, color='#DDDDDD', lw=0.8); ax.axhline(-4.1, color='#DDDDDD', lw=0.8)
    ax.text(-0.8, -2.0, 'what /\nexample', ha='right', va='top', fontsize=10, color='#777777')
    ax.text(-0.8, -4.3, 'compute\nper token', ha='right', va='top', fontsize=10, color='#777777')
    ax.text(x / 2, 7.6, 'Inkling-2-Mini, "The cat sat on the mat." -> layer 0 attention, done so far. Box depth = 7 tokens, box height ~ width of each token vector.',
            ha='center', fontsize=14)
    ax.text(x / 2, -6.2, 'Layer 0 attention weights in total: 39.6 + 14.2 = 53.8 MB per token step at batch 1  [S: tensor shapes].  '
            'One whole step of all 48 visits reads ~GBs, so at batch 1 the matmuls wait on memory, not on math.', ha='center', fontsize=11, color=R)
    ax.set_xlim(-2.2, x); ax.set_ylim(-6.8, 8.0); plt.tight_layout(); plt.show()
    print('Isometric strip of everything so far. Red = the heavy parts (weight matmuls). Next: step 10, attn_sconv, then the MoE.')
