"""Model pieces. Arrays are [tokens, ...] f32. Tags are equation numbers in spec/refmath.md."""
import numpy as np

from .formats import F32, bf, decode_mxfp8, decode_nvfp4, quant_mxfp8, quant_nvfp4

EPS = F32(1e-6)


def sigmoid(x):
    return (1 / (1 + np.exp(-x.astype(np.float64)))).astype(F32)


def rstd(x):
    return 1 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)


def rmsnorm(x, w):
    return bf(x * rstd(x) * w)


def linear(x, w):
    return bf(x @ w.T)


def attn_res(sources, queries):
    """(A1-A6) Softmax over stored blocks. queries [n,H] -> list of n streams."""
    x = np.stack(sources)
    r = rstd(x)
    out = []
    for q in np.atleast_2d(queries):
        logit = (x @ (q / np.sqrt(F32(q.size))))[..., None] * r
        e = np.exp(logit - logit.max(0))
        out.append((e * r * x).sum(0) / e.sum(0))
    return out


def controller(w, prefix, d, m):
    """(L4) Mix a cross-pass message m into stream d."""
    n = np.concatenate([bf(d * rstd(d)), bf(m * rstd(m))], -1)
    h = linear(n, w(prefix + "down_weight"))
    gain = np.tanh(h @ w(prefix + "gain_weight").T)
    forget = np.tanh(h @ w(prefix + "forget_weight").T)
    return (1 - forget) * d + gain * m


def _lagged(x, lag):
    return x if lag == 0 else np.concatenate([np.zeros_like(x[:lag]), x[:-lag]])[: len(x)]


def conv_static(x, w):
    """(L7) Causal depthwise conv. The last tap is the current token."""
    w = w[:, 0]
    acc = sum(w[:, tau] * _lagged(x, 3 - tau) for tau in range(4))
    return bf((acc + x) / np.sqrt(F32(5)))


def conv_dynamic(x, static_w, taps):
    """(L8) Causal conv with per-token taps [T,8,4]. Lag 0 is the current token."""
    acc = sum((static_w[lag] + np.repeat(taps[:, :, lag], 128, 1)) * _lagged(x, lag) for lag in range(4))
    return bf((acc + x) / F32(3))


def l2_clip(x, limit, scale=None, tau=None):
    """(L10, L11, L13)"""
    x = x if scale is None else x * scale
    y = bf(x * np.minimum(1, limit / (np.sqrt((x * x).sum(-1, keepdims=True)) + EPS)))
    return y if tau is None else bf(y * tau[:, None, None])


def attention(q, k, v, bias, sink, gate, window):
    """(L15-L17) q [T,24,128], k and v [T,8,128], bias [T,24,1024]."""
    T = len(q)
    dist = np.arange(T)[:, None] - np.arange(T)[None]
    hidden = (dist < 0) | ((dist >= window) if window else False)
    near = (dist >= 0) & (dist < 1024)
    out = np.empty_like(q)
    for h in range(24):
        s = q[:, h] @ k[:, h // 3].T / np.sqrt(F32(128))
        s = s + np.where(near, np.take_along_axis(bias[:, h], np.clip(dist, 0, 1023), 1), 0)
        s[hidden] = -np.inf
        top = s.max(-1, keepdims=True)
        e = np.exp(s - top)
        z = e.sum(-1, keepdims=True)
        lse = top + np.log(z)
        out[:, h] = (e / z) @ v[:, h // 3] * sigmoid(lse - sink[:, h, None])
    return bf(out.reshape(T, -1) * sigmoid(gate))


def route(x, w, bias):
    """(L23-L25) -> expert ids [T,8] and their weights [T,8]."""
    p = sigmoid(x @ w.T)
    ids = np.argsort(-(p + bias), axis=-1, kind="stable")[:, :8]
    g = np.take_along_axis(p, ids, -1)
    return ids, 8 * g / g.sum(-1, keepdims=True)


def swiglu(h13, gamma):
    """(Q4) Rows alternate gate and up."""
    g, u = h13[:, 0::2], h13[:, 1::2]
    return bf(4 * np.tanh(g / 4) * sigmoid(g) * 25 * np.tanh(u / 25) * gamma)


def experts(w, layer, x, ids, gamma, stats=None):
    """(Q1-Q6, X1-X6, L26) Sum of the 8 chosen experts for each token."""
    p = f"model.llm.layers.{layer}.mlp.experts."
    nv = layer < 20
    quant = quant_nvfp4 if nv else quant_mxfp8

    def matrix(name, e):
        codes, scale = w.raw(p + name)[e], w.raw(p + name + "_scale")[e]
        if nv:
            return decode_nvfp4(codes, scale, w(p + name + "_amax")[e], w(p + name + "_outer_scale_denominator")[0])
        return decode_mxfp8(codes, scale)

    xq = quant(x)
    rows = np.zeros((len(x), 8, x.shape[1]), F32)
    zero2 = np.zeros((len(x), 8), np.int16)
    for e in np.unique(ids):
        t, slot = np.nonzero(ids == e)
        act = quant(swiglu(linear(xq[t], matrix("w13_weight", e)), gamma[t, slot][:, None]))
        rows[t, slot] = linear(act, matrix("w2_weight", e))
        zero2[t, slot] = (act == 0).sum(-1)
    if stats is not None:
        stats["zero_in"].append((xq == 0).sum(-1).astype(np.int16))
        stats["zero_mid"].append(zero2)
        stats["ids"].append(ids.astype(np.uint8))
    return rows.sum(1)
