"""The reference with the arithmetic of HF Transformers v5.24.1 in the three places where it differs on purpose.

Close to HF, not equal to it: the original run may have used grouped_mm, which adds the experts in another order.

Only for part 0 of packets/D-INSTRUCT-ACC.md: how many top tokens change from this alone? The normal ref/ is not touched.
Line numbers are those of models/inkling2_loop/modeling_inkling2_loop.py.
"""
import contextlib

import numpy as np

from ixref import ops
from ixref.formats import F32, bf, decode_mxfp8, decode_nvfp4
from ixref.model import VOCAB


def experts(w, layer, x, ids, gamma, stats=None):
    """785-807. No rounding of activations to 4 or 8 bits, expert weights rounded to bf16 on load, gamma after the second matrix."""
    p, nv = f"model.llm.layers.{layer}.mlp.experts.", layer < 20

    def matrix(name, e):
        codes, scale = w.raw(p + name)[e], w.raw(p + name + "_scale")[e]
        if nv:
            return bf(decode_nvfp4(codes, scale, w(p + name + "_amax")[e], w(p + name + "_outer_scale_denominator")[0]))
        return bf(decode_mxfp8(codes, scale))

    out = np.zeros_like(x, F32)
    for e in np.unique(ids):
        t, slot = np.nonzero(ids == e)
        act = ops.swiglu(ops.linear(x[t], matrix("w13_weight", e)), F32(1))
        out[t] += ops.linear(act, matrix("w2_weight", e)) * gamma[t, slot][:, None]
    return bf(out)


def attention(q, k, v, bias, sink, gate, window):
    """115-140. The sink is one more place in the softmax. Scores and weights are rounded to bf16."""
    T = len(q)
    dist = np.arange(T)[:, None] - np.arange(T)[None]
    hidden = (dist < 0) | ((dist >= window) if window else False)
    near = (dist >= 0) & (dist < 1024)
    out = np.empty_like(q)
    for h in range(24):
        s = bf(bf(q[:, h] @ k[:, h // 3].T) * F32(128**-0.5))
        s = bf(s + np.where(near, np.take_along_axis(bias[:, h], np.clip(dist, 0, 1023), 1), 0))
        s[hidden] = -np.inf
        s = np.concatenate([s, sink[:, h, None]], 1)
        e = np.exp(s - s.max(-1, keepdims=True))
        out[:, h] = bf(bf(e / e.sum(-1, keepdims=True))[:, :-1] @ v[:, h // 3])
    return bf(out.reshape(T, -1) * ops.sigmoid(gate))


def raw_scores(states, head):
    """1815. The head's scores are rounded to bf16 before the cap."""
    return bf(states @ head[:VOCAB].T)


@contextlib.contextmanager
def style():
    """Inside this block the model in ixref runs with the functions above."""
    old = ops.experts, ops.attention
    ops.experts, ops.attention = experts, attention
    try:
        yield
    finally:
        ops.experts, ops.attention = old
