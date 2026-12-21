"""The 48-visit schedule: prelude 0-5, core 6-17 three times, coda 18-23."""
import numpy as np

from .formats import F32, Weights
from . import ops

GLOBAL = {5, 11, 17, 23}
VOCAB = 200058
DRAFT_FEATURE_VISITS = {5, 23, 41}  # the residual before these visits feeds the drafters
QK_LIMIT, REL_LIMIT = F32(22.627416997969522), F32(8)


class Model:
    def __init__(self, path, log=lambda *_: None):
        self.w, self.log = Weights(path), log
        self.trace, self.at = None, -1  # set trace to a dict to record every visit

    def keep(self, **arrays):
        """Record named arrays of the current visit as "<visit>.<name>"."""
        if self.trace is not None:
            self.trace.update({f"{self.at:02}.{k}": v for k, v in arrays.items()})

    def attention_block(self, l, streams):
        """Streams for q, k, v -> attention output A (L6-L19)."""
        w, p = self.w, f"model.llm.layers.{l}."
        a = p + "attn."
        T, is_global = len(streams[0]), l in GLOBAL
        norms = ["q_input_norm", "k_input_norm", "v_input_norm"] if is_global else ["attn_norm"] * 3
        xq, xk, xv = (ops.rmsnorm(s, w(p + n + ".weight")) for s, n in zip(streams, norms))
        q = ops.linear(xq, w(a + "wq_du.weight")).reshape(T, 24, 128)
        rel = ops.linear(xq, w(a + "wr_du.weight")).reshape(T, 24, 16)
        gate = ops.linear(xq, w(a + "gate_attn.weight"))
        sink = ops.linear(xq, w(a + "attn_sink_proj.weight"))

        def kv(name, x):
            y = ops.linear(x, w(a + f"w{name}_dv.weight"))
            c = a + f"{name}_sconv."
            if is_global:
                taps = ops.linear(x, w(c + "weight_proj")).reshape(T, 8, 4)
                y = ops.conv_dynamic(y, w(c + "static_w"), taps)
            else:
                y = ops.conv_static(y, w(c + "weight"))
            return y.reshape(T, 8, 128)

        k, v = kv("k", xk), kv("v", xv)
        tau = None
        if is_global:  # (L9)
            tau = (1 + 0.1 * np.log(np.maximum((np.arange(T) + 1) / 8192, 1))).astype(F32)
        q = ops.l2_clip(q, QK_LIMIT, w(a + "q_l2_clip.scale"), tau)
        k = ops.l2_clip(k, QK_LIMIT)
        v = ops.bf(v * ops.rstd(v))
        rel = ops.l2_clip(rel, REL_LIMIT, w(a + "rel_l2_clip.scale"), tau)
        bias = ops.bf(rel @ w(a + "rel_logits_proj.proj"))
        o = ops.attention(q, k, v, bias, sink, gate, None if is_global else 1024)
        A = ops.conv_static(ops.linear(o, w(a + "wo_ud.weight")), w(p + "attn_sconv.weight"))
        self.keep(in_q=streams[0], in_k=streams[1], in_v=streams[2], q=q, k=k, v=v, attn=o, A=A)
        return A

    def moe_block(self, l, x, stats):
        w, p = self.w, f"model.llm.layers.{l}."
        x = ops.rmsnorm(x, w(p + "mlp_norm.weight"))
        ids, gamma = ops.route(x, w(p + "mlp.gate.weight"), w(p + "mlp.gate.bias"))
        out = ops.experts(w, l, x, ids, gamma, stats)
        F = ops.conv_static(out, w(p + "mlp_sconv.weight"))
        self.keep(moe_x=x, ids=ids, gamma=gamma, moe_out=out, F=F)
        return F

    def visit(self, l, blocks, partial, bank, stats):
        """One layer visit. Returns the new (blocks, partial)."""
        w, r = self.w, "model.llm.attn_res."
        n = 3 if l in GLOBAL else 1
        s = ops.attn_res(blocks + [partial], w(r + f"attn_queries.{l - 1}")) if blocks else [partial] * n
        s = s if len(s) == 3 else s * 3

        def mix(name, x, query):  # (L2-L5)
            message = ops.attn_res(bank, query)[0]
            return ops.controller(w, f"model.llm.layers.{l}.controllers.{name}.", x, message)

        if bank:
            main = w("model.llm.middle_cycle_cross_pass_queries")
            kv = w("model.llm.middle_cycle_cross_pass_kv_queries")
            j = 2 * (l - 6)
            s = [mix("attn", s[0], main[j]), mix("k", s[1], kv[j]), mix("v", s[2], kv[j + 1])]
        A = self.attention_block(l, s)
        boundary = l % 6 == 0
        sources = blocks + ([partial, A] if boundary else [partial + A])
        u = ops.attn_res(sources, w(r + f"mlp_queries.{l}"))[0]
        if bank:
            u = mix("mlp", u, main[j + 1])
        F = self.moe_block(l, u, stats)
        if boundary:
            return blocks + [partial], ops.bf(A + F)
        return blocks, ops.bf(partial + A + F)

    def hidden(self, tokens, stats=None):
        """Final normalised hidden states [T,2304] (O1)."""
        w, self.at = self.w, -1
        x0 = (w.raw("model.llm.embed.weight")[tokens].astype(np.uint32) << 16).view(F32)
        x0 = ops.rmsnorm(x0, w("model.llm.embed_norm.weight"))
        blocks, partial = [], x0

        def sweep(layers, blocks, partial, bank=None, tag=0):
            for l in layers:
                if stats is not None and len(stats["ids"]) in DRAFT_FEATURE_VISITS:
                    stats["features"].append(partial)
                self.at += 1
                self.keep(layer=np.array(l), partial_in=partial)
                blocks, partial = self.visit(l, blocks, partial, bank, stats)
                self.keep(partial_out=partial)
                self.log(f"pass {tag} layer {l} rms {np.sqrt((partial**2).mean()):.3f}")
            return blocks, partial

        blocks, prelude = sweep(range(6), blocks, partial)
        start, bank = blocks, None
        for p in range(3):  # every pass restarts from the prelude output
            blocks, partial = sweep(range(6, 18), start, prelude, bank, p)
            bank = [blocks[2], partial]
        blocks, partial = sweep(range(18, 24), blocks, partial)
        y = ops.attn_res(blocks + [partial], w("model.llm.attn_res.output_query"))[0]
        return ops.rmsnorm(y, w("model.llm.norm.weight"))

    def logits(self, y):
        """(O2-O4)"""
        return 30 * np.tanh(y @ self.w("model.llm.unembed.weight")[:VOCAB].T / 30)
