"""hf_style.py on made-up data.   uv run --with numpy python ref/tests/hf_style.py"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hf_style  # noqa: E402
from ixref import ops  # noqa: E402
from ixref.formats import F32, bf  # noqa: E402

rng = np.random.default_rng(3)
H, M, E = 64, 32, 12


class Made:
    """Weights of 12 small experts, in the stored formats."""

    def __init__(self, nv):
        cols = lambda n: n // 2 if nv else n  # noqa: E731
        block, self.t = 16 if nv else 32, {}
        for name, rows, width in (("w13_weight", 2 * M, H), ("w2_weight", H, M)):
            codes = rng.integers(0, 256, (E, rows, cols(width)), np.uint8)
            if not nv:
                codes = codes & 0xBF  # small numbers, no NaN
            self.t[name] = codes
            self.t[name + "_scale"] = rng.integers(*((40, 60) if nv else (118, 122)), (E, rows, width // block)).astype(np.uint8)
            self.t[name + "_amax"] = np.full(E, 0.5, F32)
            self.t[name + "_outer_scale_denominator"] = np.full(1, 2.0, F32)

    def raw(self, name):
        return self.t[name.split("experts.")[1]]

    __call__ = raw


T = 40
x = bf(rng.normal(size=(T, H)).astype(F32))
ids = np.stack([rng.permutation(E)[:8] for _ in range(T)])
gamma = rng.dirichlet(np.ones(8), T).astype(F32) * 8
for layer in (3, 21):
    w = Made(layer < 20)
    ours, theirs = ops.experts(w, layer, x, ids, gamma), hf_style.experts(w, layer, x, ids, gamma)
    # Without the rounding of activations, ours must come within bf16 rounding of theirs. With it, further away.
    old = ops.quant_nvfp4, ops.quant_mxfp8
    ops.quant_nvfp4 = ops.quant_mxfp8 = lambda a: a
    plain = ops.experts(w, layer, x, ids, gamma)
    ops.quant_nvfp4, ops.quant_mxfp8 = old
    size = np.abs(theirs).max()
    near, far = np.abs(plain - theirs).max() / size, np.abs(ours - theirs).max() / size
    print(f"layer {layer}: rounding only {near:.4f}, with activation rounding {far:.4f}")
    assert size > 0 and near < 0.02 and far > 2 * near

# Attention: the sink as one more place in the softmax equals the sigmoid of ref/, up to rounding.
q, k, v = (bf(rng.normal(size=(T, n, 128)).astype(F32)) for n in (24, 8, 8))
bias, sink = bf(rng.normal(size=(T, 24, 1024)).astype(F32)), bf(rng.normal(size=(T, 24)).astype(F32))
gate = bf(rng.normal(size=(T, 24 * 128)).astype(F32))
for window in (None, 16):
    a, b = ops.attention(q, k, v, bias, sink, gate, window), hf_style.attention(q, k, v, bias, sink, gate, window)
    assert np.abs(a - b).max() < 0.03 * np.abs(a).max() and (a != b).any()

before = ops.experts, ops.attention
try:
    with hf_style.style():
        assert (ops.experts, ops.attention) == (hf_style.experts, hf_style.attention)
        raise KeyError
except KeyError:
    pass
assert (ops.experts, ops.attention) == before, "the normal reference must come back"
print("hf_style: ok")
