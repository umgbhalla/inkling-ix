"""DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2), greedy and T=1 scoring. The RedHatAI drafter has another shape and does not load here.

Follows sglang srt/models/dflash.py and the patch shipped with the weights.
Input block: the newest token, then 7 mask tokens. All 7 drafts come from one call.
"""
import numpy as np

from .formats import F32, Weights, bf, widen_bf16
from .ops import linear, rmsnorm

BLOCK, MASK, TOP_K, LAYERS = 8, 200056, 16, 5


def rope(x, pos):
    """x [T, heads, 128], theta 10000, half rotation."""
    freq = 10000.0 ** (-np.arange(0, 128, 2) / 128)
    a = np.outer(pos, freq)
    cos, sin = np.cos(a)[:, None].astype(F32), np.sin(a)[:, None].astype(F32)
    lo, hi = x[..., :64], x[..., 64:]
    return bf(np.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], -1))


def block_conv(x, base, delta):
    """Two-tap conv inside the block. base [2,H], delta [8,2,144] in groups of 16."""
    c = base + np.repeat(delta, 16, -1)
    previous = np.concatenate([np.zeros_like(x[:1]), x[:-1]])
    return bf(c[:, 0] * x + c[:, 1] * previous)


class DFlash2:
    def __init__(self, path, target_weights, vocab):
        self.w = Weights(path)
        head = target_weights("model.llm.unembed.weight")[:vocab]
        self.head, self.target = head, target_weights
        self.weights = {k: self.w(k) for k in self.w.header if k != "__metadata__" and "codebook" not in k}

    def embed(self, tokens):
        raw = self.target.raw("model.llm.embed.weight")[tokens]
        return rmsnorm(widen_bf16(raw), self.target("model.llm.embed_norm.weight"))

    def context(self, features):
        """features [T, 4*2304] -> per-layer (k, v) for every committed token."""
        w = self.weights
        h = rmsnorm(linear(features, w["fc.weight"]), w["hidden_norm.weight"])
        return [self._kv(h, i, np.arange(len(h))) for i in range(LAYERS)]

    def _kv(self, h, i, pos):
        w, p = self.weights, f"layers.{i}.self_attn."
        k = linear(h, w[p + "k_proj.weight"]).reshape(-1, 8, 128)
        v = linear(h, w[p + "v_proj.weight"]).reshape(-1, 8, 128)
        return rope(rmsnorm(k, w[p + "k_norm.weight"]), pos), v

    def _attention(self, h, i, pos, context):
        w, p = self.weights, f"layers.{i}.self_attn."
        q = rmsnorm(linear(h, w[p + "q_proj.weight"]).reshape(-1, 32, 128), w[p + "q_norm.weight"])
        q = rope(q, pos)
        k, v = self._kv(h, i, pos)
        k, v = np.concatenate([context[0], k]), np.concatenate([context[1], v])
        k, v = np.repeat(k, 4, 1), np.repeat(v, 4, 1)
        s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(F32(128))
        e = np.exp(s - s.max(-1, keepdims=True))
        o = np.einsum("hqk,khd->qhd", e / e.sum(-1, keepdims=True), v)
        return linear(bf(o.reshape(len(h), -1)), w[p + "o_proj.weight"])

    def _wrapped(self, x, name, f):
        """conv -> sublayer -> conv, both kernels from one projection of the input."""
        w = self.weights
        d = linear(x, w[name + ".kernel_projection.weight"]).reshape(BLOCK, 2, 2, 144)
        base = w[name + ".base_kernel"]
        return block_conv(f(block_conv(x, base[0], d[:, 0])), base[1], d[:, 1])

    def draft_hidden(self, anchor, n, context):
        """Hidden rows for the 7 draft slots after token `anchor` at position n."""
        w = self.weights
        x = self.embed(np.array([anchor] + [MASK] * (BLOCK - 1)))
        pos = np.arange(n, n + BLOCK)
        for i in range(LAYERS):
            p = f"layers.{i}."
            past = (context[i][0][:n], context[i][1][:n])
            h = rmsnorm(x, w[p + "input_layernorm.weight"])
            x = bf(x + self._wrapped(h, p + "attention_conv", lambda t: self._attention(t, i, pos, past)))
            h = rmsnorm(x, w[p + "post_attention_layernorm.weight"])

            def mlp(t):
                g = linear(t, w[p + "mlp.gate_proj.weight"])
                return linear(bf(g / (1 + np.exp(-g)) * linear(t, w[p + "mlp.up_proj.weight"])), w[p + "mlp.down_proj.weight"])

            x = bf(x + self._wrapped(h, p + "mlp_conv", mlp))
        return rmsnorm(x, w["norm.weight"])[1:]

    def candidates(self, hidden):
        """Top-16 tokens and raw logits for each slot, best first."""
        s = hidden @ self.head.T
        ids = np.argpartition(-s, TOP_K, axis=-1)[:, :TOP_K]
        v = np.take_along_axis(s, ids, -1)
        order = np.argsort(-v, axis=-1, kind="stable")
        return np.take_along_axis(ids, order, -1), np.take_along_axis(v, order, -1)

    def scores(self, hidden, ids, unary, slot, previous):
        """Selector scores of slot's 16 candidates, given the token before it."""
        def code(name, t):
            return widen_bf16(self.w.raw(f"candidate_selector.{name}")[t])

        h = hidden[slot] @ self.weights["candidate_selector.hidden_projection.weight"].T
        s = unary[slot] + code("successor_codebook", ids[slot]) @ (code("predecessor_codebook", previous) * h)
        return 30 * np.tanh(s / 30)
