"""Loss of the engine and of the CPU reference on one text, split by position.

usage: loss_long.py MODEL_DIR ENGINE_HIDDEN REFERENCE_DUMP.npz [POSITION ...]
ENGINE_HIDDEN comes from `ix hidden`. The positions split the text, 1024 (the local attention window) by default.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ref"))
from ixref.formats import Weights  # noqa: E402

ref = np.load(sys.argv[3])
text = ref["tokens"]
ours = np.fromfile(sys.argv[2], "<f4").reshape(-1, 2304)
assert len(ours) == len(text)
head = Weights(pathlib.Path(sys.argv[1]) / "model-00001-of-00001.safetensors")("model.llm.unembed.weight")[:200058]


def score(y):
    z = 30 * np.tanh(y @ head.T / 30).astype(np.float64)
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


rows = []
for i in range(0, len(text) - 1, 32):
    j = min(i + 32, len(text) - 1)
    a, b, want = score(ours[i:j]), score(ref["y"][i:j]), text[i + 1 : j + 1]
    n = np.arange(j - i)
    rows.append(np.stack([-a[n, want], -b[n, want], a.argmax(-1) == b.argmax(-1), (np.exp(b) * (b - a)).sum(-1)], 1))
rows = np.concatenate(rows)
cuts = [0] + [int(x) for x in sys.argv[4:] or ["1024"]] + [len(rows)]
for lo, hi in list(zip(cuts, cuts[1:])) + [(0, len(rows))]:
    r = rows[lo:hi]
    if len(r):
        d = r[:, 0] - r[:, 1]
        print(f"positions {lo:5}-{hi:<5} engine {r[:, 0].mean():.4f}  reference {r[:, 1].mean():.4f}  "
              f"difference {d.mean():+.4f} +- {d.std() / len(d) ** 0.5:.4f}  same top token {r[:, 2].mean():.3f}  KL {r[:, 3].mean():.5f}")
