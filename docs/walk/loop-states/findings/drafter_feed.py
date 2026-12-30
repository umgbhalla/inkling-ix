"""Drafter acceptance with different feature tensors (the decisive H5 / caveat-(c)1 test).
usage: python -I drafter_feed.py OUT.json DRAFTER(incoai|redhat) TAG=trace.npz ...
Runs the published DFlash2 drafter (ref/ixref/dflash2.py arithmetic, generalised to the RedHat shape from
engine/Drafter.swift Shape.redhat) teacher-forced on traced texts. For every anchor n: context = features of
tokens < n, anchor = token n, 7 greedy guesses (top-16 + selector). Scores: per-slot agreement with the target's
greedy token on the true prefix (g[m] = argmax logits(y[m-1])) and the teacher-forced run length vs the text."""
import sys, json, time, numpy as np
sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref")
from ixref.formats import F32, Weights, bf, widen_bf16
from ixref.ops import linear, rmsnorm
from ixref.dflash2 import block_conv
sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/docs/walk/loop-states/findings")
import mixed_vs_partial as mvp

TARGET = "/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
SHAPES = {  # engine/Drafter.swift Shape + config.json [S]
    "incoai": dict(path="/tmp/mvp_inc/model.safetensors", layers=5, heads=32, mask=200056, theta=1e4, first=1, normed=True, softcap=30.0),
    "redhat": dict(path="/Users/umang/models/Inkling-2-Mini-DFlash2-RedHat/model.safetensors", layers=3, heads=24, mask=200058, theta=1e6, first=0, normed=False, softcap=0.0),
}
BLOCK, TOPK, VOCAB = 8, 16, 200058

def rope(x, pos, theta):
    freq = theta ** (-np.arange(0, 128, 2) / 128)
    a = np.outer(pos, freq); c, s = np.cos(a)[:, None].astype(F32), np.sin(a)[:, None].astype(F32)
    lo, hi = x[..., :64], x[..., 64:]
    return bf(np.concatenate([lo * c - hi * s, hi * c + lo * s], -1))

class Drafter:
    def __init__(self, name, target):
        self.s = SHAPES[name]; self.w = Weights(self.s["path"]); self.t = target
        self.W = {k: self.w(k) for k in self.w.header if k != "__metadata__" and "codebook" not in k}
        self.head = np.ascontiguousarray(target("model.llm.unembed.weight")[:VOCAB])
        # page the selector codebooks in once (mmap page faults are slow under background QoS)
        self.code = {nm: np.array(self.w.raw(f"candidate_selector.{nm}")) for nm in ("successor_codebook", "predecessor_codebook")}
    def embed(self, toks):
        raw = widen_bf16(self.t.raw("model.llm.embed.weight")[toks])
        return rmsnorm(raw, self.t("model.llm.embed_norm.weight")) if self.s["normed"] else raw
    def kv(self, h, i, pos):
        W, p = self.W, f"layers.{i}.self_attn."
        k = linear(h, W[p + "k_proj.weight"]).reshape(-1, 8, 128); v = linear(h, W[p + "v_proj.weight"]).reshape(-1, 8, 128)
        return rope(rmsnorm(k, W[p + "k_norm.weight"]), pos, self.s["theta"]), v
    def context(self, feats):
        h = rmsnorm(linear(bf(feats), self.W["fc.weight"]), self.W["hidden_norm.weight"])
        return [self.kv(h, i, np.arange(len(h))) for i in range(self.s["layers"])]
    def attn(self, h, i, pos, past):
        W, p, H = self.W, f"layers.{i}.self_attn.", self.s["heads"]
        q = rope(rmsnorm(linear(h, W[p + "q_proj.weight"]).reshape(-1, H, 128), W[p + "q_norm.weight"]), pos, self.s["theta"])
        k, v = self.kv(h, i, pos)
        k, v = np.concatenate([past[0], k]), np.concatenate([past[1], v]); g = H // 8
        k, v = np.repeat(k, g, 1), np.repeat(v, g, 1)
        sc = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(F32(128)); e = np.exp(sc - sc.max(-1, keepdims=True))
        o = np.einsum("hqk,khd->qhd", e / e.sum(-1, keepdims=True), v)
        return linear(bf(o.reshape(len(h), -1)), W[p + "o_proj.weight"])
    def wrapped(self, x, name, f):
        d = linear(x, self.W[name + ".kernel_projection.weight"]).reshape(BLOCK, 2, 2, 144); base = self.W[name + ".base_kernel"]
        return block_conv(f(block_conv(x, base[0], d[:, 0])), base[1], d[:, 1])
    def hidden(self, anchor, n, ctx):
        W = self.W; x = self.embed(np.array([anchor] + [self.s["mask"]] * (BLOCK - 1))); pos = np.arange(n, n + BLOCK)
        for i in range(self.s["layers"]):
            p = f"layers.{i}."; past = (ctx[i][0][:n], ctx[i][1][:n])
            h = rmsnorm(x, W[p + "input_layernorm.weight"])
            x = bf(x + self.wrapped(h, p + "attention_conv", lambda t: self.attn(t, i, pos, past)))
            h = rmsnorm(x, W[p + "post_attention_layernorm.weight"])
            def mlp(t):
                g = linear(t, W[p + "mlp.gate_proj.weight"])
                return linear(bf(g / (1 + np.exp(-g)) * linear(t, W[p + "mlp.up_proj.weight"])), W[p + "mlp.down_proj.weight"])
            x = bf(x + self.wrapped(h, p + "mlp_conv", mlp))
        f = self.s["first"]
        return rmsnorm(x, W["norm.weight"])[f:f + 7]          # 7 guess rows: guess j predicts token n+1+j
    def hidden_batch(self, toks, ns, ctx):
        """hidden() for many anchors at once: weights stream once per layer, attention per anchor."""
        W, A = self.W, len(ns)
        x = self.embed(np.array([t for a in toks for t in [a] + [self.s["mask"]] * (BLOCK - 1)]))
        pos = np.concatenate([np.arange(n, n + BLOCK) for n in ns])
        H = self.s["heads"]
        for i in range(self.s["layers"]):
            p = f"layers.{i}."; sa = p + "self_attn."
            def attn_all(t):
                q = rope(rmsnorm(linear(t, W[sa + "q_proj.weight"]).reshape(-1, H, 128), W[sa + "q_norm.weight"]), pos, self.s["theta"])
                k, v = self.kv(t, i, pos); outs = []
                for a, n in enumerate(ns):
                    r = slice(a * BLOCK, (a + 1) * BLOCK)
                    kk = np.repeat(np.concatenate([ctx[i][0][:n], k[r]]), H // 8, 1); vv = np.repeat(np.concatenate([ctx[i][1][:n], v[r]]), H // 8, 1)
                    sc = np.einsum("qhd,khd->hqk", q[r], kk) / np.sqrt(F32(128)); e = np.exp(sc - sc.max(-1, keepdims=True))
                    outs.append(np.einsum("hqk,khd->qhd", e / e.sum(-1, keepdims=True), vv).reshape(BLOCK, -1))
                return linear(bf(np.concatenate(outs)), W[sa + "o_proj.weight"])
            def wrapped(t, name, f):
                d = linear(t, W[name + ".kernel_projection.weight"]).reshape(A, BLOCK, 2, 2, 144); base = W[name + ".base_kernel"]
                c1 = np.concatenate([block_conv(t[a * BLOCK:(a + 1) * BLOCK], base[0], d[a, :, 0]) for a in range(A)])
                y = f(c1)
                return np.concatenate([block_conv(y[a * BLOCK:(a + 1) * BLOCK], base[1], d[a, :, 1]) for a in range(A)])
            def mlp(t):
                g = linear(t, W[p + "mlp.gate_proj.weight"])
                return linear(bf(g / (1 + np.exp(-g)) * linear(t, W[p + "mlp.up_proj.weight"])), W[p + "mlp.down_proj.weight"])
            h = rmsnorm(x, W[p + "input_layernorm.weight"])
            x = bf(x + wrapped(h, p + "attention_conv", attn_all))
            h = rmsnorm(x, W[p + "post_attention_layernorm.weight"])
            x = bf(x + wrapped(h, p + "mlp_conv", mlp))
        f = self.s["first"]
        out = rmsnorm(x, W["norm.weight"]).reshape(A, BLOCK, -1)
        return [out[a, f:f + 7] for a in range(A)]

    def guesses(self, hid, anchor, s=None):
        s = hid @ self.head.T if s is None else s
        ids = np.argpartition(-s, TOPK, axis=-1)[:, :TOPK]; un = np.take_along_axis(s, ids, -1)
        code = lambda nm, t: widen_bf16(self.code[nm][t])
        hp = hid @ self.W["candidate_selector.hidden_projection.weight"].T
        prev, out = anchor, []
        for j in range(len(hid)):
            sc = un[j] + code("successor_codebook", ids[j]) @ (code("predecessor_codebook", prev) * hp[j])
            if self.s["softcap"]: sc = self.s["softcap"] * np.tanh(sc / self.s["softcap"])
            prev = int(ids[j][int(sc.argmax())]); out.append(prev)
        return out, [int(a) for a in s.argmax(-1)]

def variants(s, d, name):
    P = lambda v, n: d[f"{v:02d}.{n}"].astype(np.float32)
    rs = lambda m, p: m * (mvp.rms(p) / mvp.rms(m))[:, None].astype(np.float32)   # mix, rescaled to the partial's rms
    if name == "incoai":
        return {
            "partial (upstream)": [s["P5"], s["P23"], s["P41"], s["y"]],
            "mixed q (pre-ctrl)": [s["M5q"], s["M23q"], s["M41q"], s["y"]],
            "attn in_q (traced)": [s["T5q"], s["T23q"], s["T41q"], s["y"]],
            "mixed q, partial rms": [rs(s["M5q"], s["P5"]), rs(s["M23q"], s["P23"]), rs(s["M41q"], s["P41"]), s["y"]],
            "partial one visit late": [P(5, "partial_out"), P(23, "partial_out"), P(41, "partial_out"), s["y"]],
            "y only (taps zeroed)": [0 * s["P5"], 0 * s["P23"], 0 * s["P41"], s["y"]],
        }
    return {
        "partial (upstream)": [s["x0"], s["P41"], s["P42"], s["P47"], s["y"]],
        "mixed q (pre-ctrl)": [s["x0"], s["M41q"], s["M42q"], s["M47q"], s["y"]],
        "attn in_q (traced)": [s["x0"], s["T41q"], s["T42q"], s["T47q"], s["y"]],
        "mixed q, partial rms": [s["x0"], rs(s["M41q"], s["P41"]), rs(s["M42q"], s["P42"]), rs(s["M47q"], s["P47"]), s["y"]],
        "partial one visit early": [s["x0"], P(39, "partial_out"), P(40, "partial_out"), P(45, "partial_out"), s["y"]],
        "y only (taps zeroed)": [0 * s["x0"], 0 * s["P41"], 0 * s["P42"], 0 * s["P47"], s["y"]],
    }

def main():
    outp, name = sys.argv[1], sys.argv[2]
    target = Weights(TARGET); D = Drafter(name, target); res = {}
    for a in sys.argv[3:]:
        tag, path = a.split("=", 1); t0 = time.time()
        s, _, _ = mvp.load(path); d = np.load(path); tok = s["tokens"].astype(int); T = len(tok)
        g = np.full(T + 1, -1); g[1:] = (s["y"] @ D.head.T).argmax(-1)      # g[m]: target greedy token at position m
        for vn, parts in variants(s, d, name).items():
            ctx = D.context(np.concatenate(parts, -1))
            slot_g, slot_t, run_t, run_g = np.zeros(7), np.zeros(7), [], []
            cnt = np.zeros(7)
            anchors = list(range(1, T - 1))
            hids = D.hidden_batch([int(tok[n]) for n in anchors], anchors, ctx)
            logits = np.concatenate(hids) @ D.head.T                          # one GEMM for all anchors
            for a, n in enumerate(anchors):
                gs, _ = D.guesses(hids[a], int(tok[n]), logits[7 * a: 7 * a + 7])
                rt, rg, alive_t, alive_g = 0, 0, True, True
                for j, x in enumerate(gs):
                    m = n + 1 + j
                    if m < T:
                        cnt[j] += 1; slot_t[j] += x == tok[m]; slot_g[j] += x == g[m]
                        alive_t = alive_t and x == tok[m]; rt += alive_t
                        alive_g = alive_g and x == g[m] and (j == 0 or tok[m - 1] == g[m - 1]); rg += alive_g
                run_t.append(rt); run_g.append(rg)
            res[f"{tag}|{vn}"] = dict(slot_vs_greedy=(slot_g / np.maximum(cnt, 1)).round(3).tolist(),
                                     slot_vs_text=(slot_t / np.maximum(cnt, 1)).round(3).tolist(),
                                     run_vs_text=float(np.mean(run_t)), run_vs_greedy=float(np.mean(run_g)), anchors=len(run_t))
            r = res[f"{tag}|{vn}"]
            print(f"{name} {tag:5s} {vn:24s} g1 {r['slot_vs_greedy'][0]:.3f} g2 {r['slot_vs_greedy'][1]:.3f} run_text {r['run_vs_text']:.3f} run_greedy {r['run_vs_greedy']:.3f}", flush=True)
        print(tag, "secs", round(time.time() - t0, 1), flush=True)
    json.dump(res, open(outp, "w"), indent=1)

if __name__ == "__main__":
    main()
