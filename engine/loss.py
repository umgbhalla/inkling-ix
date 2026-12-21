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
# Only the final hidden state and next token are needed from each record.
record = np.dtype([("skip", "V", 48 * visit), ("y", "<f4", (2304,)), ("next", "<u4")])
t = np.memmap(sys.argv[2], dtype=record, mode="r")
assert len(t) == len(text)
head = Weights(pathlib.Path(sys.argv[1]) / "model-00001-of-00001.safetensors")("model.llm.unembed.weight")[:200058]


def score(y):
    z = 30 * np.tanh(y @ head.T / 30).astype(np.float64)
    z -= z.max(-1, keepdims=True)
    z -= np.log(np.exp(z).sum(-1, keepdims=True))
    return z


a, b = score(np.array(t["y"])), score(ref["y"])
engine_pick, ref_pick = a.argmax(-1), b.argmax(-1)
# Keep the KL temporaries to a single vocabulary row.
mean_kl = np.mean([(np.exp(q) * (q - p)).sum() for p, q in zip(a, b)])
row = np.arange(len(text) - 1)
for name, p, pick in (("engine", a, engine_pick), ("reference", b, ref_pick)):
    print(f"{name:9} loss {-p[row, text[1:]].mean():.4f} nats, top-1 {np.mean(pick[:-1] == text[1:]):.3f}")
print(f"same top token {np.mean(engine_pick == ref_pick):.3f}, "
      f"mean KL {mean_kl:.5f} nats, GPU pick = argmax of its y {np.mean(engine_pick == t['next']):.3f}")
