"""Test the spec/18 ideas on REAL activations dumped by ref/run.py.

usage: real_stats.py MODEL_DIR dump.npz [dump.npz ...]
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ref"))
from ixref.formats import Weights  # noqa: E402

VOCAB = 200058
model, dumps = pathlib.Path(sys.argv[1]), [np.load(p) for p in sys.argv[2:]]


def experts():
    ids = [d["ids"] for d in dumps]  # [visit, token, 8]
    print("\n## distinct experts per visit for k neighbouring tokens (of 128)")
    for k in (1, 2, 4, 8, 16):
        n = [len(np.unique(v[t : t + k])) for a in ids for v in a for t in range(0, len(v) - k + 1, k)]
        if n:
            print(f"k={k:2d} mean {np.mean(n):5.1f}  uniform guess {128 * (1 - (1 - 8 / 128) ** k):5.1f}")
    same = [len(np.intersect1d(a[6 + 12 * p + l, t], a[18 + 12 * p + l, t]))
            for a in ids for p in range(2) for l in range(12) for t in range(a.shape[1])]
    print(f"same token, same layer, next loop pass: {np.mean(same) / 8:.1%} of experts reused")


def zeros():
    print("\n## inputs that quantise to exactly zero")
    zin = np.concatenate([d["zero_in"] for d in dumps], 1) / 2304
    mid = np.concatenate([d["zero_mid"] for d in dumps], 1) / 1152
    for name, part in (("NVFP4 visits", slice(0, 44)), ("MXFP8 visits", slice(44, 48))):
        a, b = zin[part].mean(), mid[part].mean()
        print(f"{name}: first matrix {a:.1%}, second matrix {b:.1%}, bytes skippable {(2 * a + b) / 3:.1%}")


def head():
    print("\n## certified head: rows left after the screen")
    w = Weights(model / "model-00001-of-00001.safetensors")("model.llm.unembed.weight")[:VOCAB]
    y = np.concatenate([d["y"] for d in dumps])
    exact = y @ w.T
    noise = np.random.default_rng(0).gumbel(size=exact.shape).astype(np.float32)
    cap = lambda s: 30 * np.tanh(s / 30)
    norm = np.linalg.norm(y, axis=1)[:, None]
    margin = np.sort(exact, 1)[:, -2:]
    print(f"positions {len(y)}, |h| median {np.median(norm):.1f}, top1-top2 logit gap median {np.median(margin[:, 1] - margin[:, 0]):.2f}")
    for bits in (3, 4, 5, 6):
        q = np.empty_like(w)
        for i in range(0, VOCAB, 20000):
            b = w[i : i + 20000].reshape(-1, 32)
            m = np.abs(b).max(1, keepdims=True)
            s = np.where(m > 0, m / (2 ** (bits - 1) - 1), 1)
            q[i : i + 20000] = (np.rint(b / s) * s).reshape(-1, 2304)
        radius = norm * np.linalg.norm(w - q, axis=1)[None]
        s = y @ q.T
        for name, f in (("greedy", lambda v: v), ("sampled T=1", lambda v: cap(v) + noise)):
            lo, hi = f(s - radius), f(s + radius)
            keep = hi >= lo.max(1, keepdims=True)
            n, win = keep.sum(1), f(exact).argmax(1)
            print(f"{bits} bits {name:12s} median {int(np.median(n)):7d}  p90 {int(np.percentile(n, 90)):7d}  max {n.max():7d}"
                  f"  over 1% of rows: {np.mean(n > VOCAB // 100):.0%}  winner kept {keep[np.arange(len(y)), win].all()}")


for d in dumps:
    print(f"text: {len(d['tokens'])} tokens, loss {d['loss'].mean():.3f}")
experts()
zeros()
head()
