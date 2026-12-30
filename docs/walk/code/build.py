"""Regenerate every figure and printed output of the layer-0 walk.

Usage:  IX_MODEL=~/models/Inkling-2-Mini-Instruct  python -I docs/walk/code/build.py
Writes docs/walk/img/<step>-<n>.png and <step>.txt. CPU only, about 2 min (the full pass with logit lens is most of it), reads ~100 MB of weights.
"""
import os, io, contextlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); IMG = os.path.join(HERE, '..', 'img')
G = globals()
for f in ('ink', 'walk', 'emb', 'rms', 'map', 'next4', 'next6', 'next7', 'rgs', 'lg', 'next8', 'next9', 'iso', 'next10', 'iso2', 'flow', 'next13', 'layer', 'full', 'report'):
    with contextlib.redirect_stdout(io.StringIO()): exec(open(os.path.join(HERE, f + '.py')).read(), G)
STEPS = [('01-tokens', 'step1()'), ('02-embedding', 'X = emb()'), ('03-rmsnorm', 'rmsnorm_demo(X)'), ('04-map', 'progress()'),
         ('05-attn-input', 'next4()'), ('06-projections', 'next6()'), ('07-kv-conv', 'next7()'), ('08-rel-sink-gate', 'rgs()'),
         ('09-local-global', 'local_global()'), ('10-clips', 'next8()'), ('11-attention', 'next9()'), ('12-iso-strip', 'iso()'),
         ('13-mix-router', 'next10()'), ('14-iso-matmul', 'iso2()'), ('15-flow', 'flow()'), ('16-experts', 'next13()'), ('17-layers-1-4', 'layer1()'), ('18-full-pass', 'full_report()')]
for name, call in STEPS:
    k = [0]
    def show():
        k[0] += 1; plt.savefig(os.path.join(IMG, '%s-%d.png' % (name, k[0])), dpi=72, bbox_inches='tight'); plt.close('all')
    plt.show = show; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(call, G)
    open(os.path.join(IMG, name + '.txt'), 'w').write(buf.getvalue())
    print(name, k[0], 'figures')
