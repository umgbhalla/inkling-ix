"""Loss of an engine trace next to the CPU reference on the same text.

usage: loss.py MODEL_DIR ENGINE_TRACE REFERENCE_DUMP.npz
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ref"))
from ixref.formats import Weights  # noqa: E402

ref = np.load(sys.argv[3])
text = ref["tokens"]
visit = (3072 + 3072 + 2304 + 8 + 2304 + 2304 + 8 + 1024) * 4  # bytes per visit, see main.swift
t = np.fromfile(sys.argv[2], np.dtype([("skip", "V", 48 * visit), ("y", "<f4", (2304,)), ("next", "<u4")]))
assert len(t) == len(text)
head = Weights(pathlib.Path(sys.argv[1]) / "model-00001-of-00001.safetensors")("model.llm.unembed.weight")[:200058]


def score(y):
    z = 30 * np.tanh(y @ head.T / 30).astype(np.float64)
    top = z.max(-1, keepdims=True)
    return z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))


a, b = score(t["y"].copy()), score(ref["y"])
row = np.arange(len(text) - 1)
for name, p in (("engine", a), ("reference", b)):
    print(f"{name:9} loss {-p[row, text[1:]].mean():.4f} nats, top-1 {np.mean(p[:-1].argmax(-1) == text[1:]):.3f}")
print(f"same top token {np.mean(a.argmax(-1) == b.argmax(-1)):.3f}, "
      f"mean KL {(np.exp(b) * (b - a)).sum(-1).mean():.5f} nats, GPU pick = argmax of its y {np.mean(a.argmax(-1) == t['next']):.3f}")
