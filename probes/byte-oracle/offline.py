"""Which bytes of a written token are really needed? Reads dumps of ref/run.py --dump.

usage: offline.py dump.npz [...]
zeros: share of rounded inputs that are 0, so their weight column is not needed (L0: exact)
experts: how many different experts a set of token visits needs per layer, 8 = perfect sharing
"""
import sys
import numpy as np

LOOP = [(6 + i, 18 + i, 30 + i) for i in range(12)]  # the same layer in passes 1, 2, 3
union = lambda *a: np.mean([len(set(np.concatenate(r))) for r in zip(*a)])
for path in sys.argv[1:]:
    d = np.load(path)
    zi, zm, ids = d["zero_in"], d["zero_mid"], d["ids"]  # visits first
    print(path.split("/")[-1], "tokens", len(d["tokens"]), zi.shape, zm.shape, ids.shape)
    coda8 = slice(44, 48)
    print("  zero inputs   4-bit layers %.3f   8-bit layers %.3f" % (zi[:44].mean() / 2304, zi[coda8].mean() / 2304))
    print("  zero middles  4-bit layers %.3f   8-bit layers %.3f" % (zm[:44].mean() / 1152, zm[coda8].mean() / 1152))
    print("  zero middles by visit", (zm.mean((1, 2)) / 1152).round(2).tolist())
    same = [union(ids[a], ids[b], ids[c]) for a, b, c in LOOP]
    wave = [union(ids[c][:-2], ids[b][1:-1], ids[a][2:]) for a, b, c in LOOP]
    three = [union(ids[c][:-2], ids[c][1:-1], ids[c][2:]) for a, b, c in LOOP]
    print("  experts per loop layer: one token over 3 passes %.1f | wave of 3 tokens on 3 passes %.1f | 3 neighbours, one pass %.1f (24 = nothing shared)" % (np.mean(same), np.mean(wave), np.mean(three)))
    prev = [np.mean([len(set(x) & set(y)) for x, y in zip(ids[v][1:], ids[v][:-1])]) for v in range(48)]
    print("  of 8 experts, also used by the token before: %.2f" % np.mean(prev))
