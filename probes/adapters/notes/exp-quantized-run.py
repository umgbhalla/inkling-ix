#!/usr/bin/env python3
"""Does baking change what the model computes? Runs the project's CPU reference on one short coding chat, once per setup.

uv run --no-project --with numpy --with tokenizers==0.23.1 python -B exp-quantized-run.py run base WORKDIR
uv run --no-project --with numpy --with tokenizers==0.23.1 python -B exp-quantized-run.py together SETUP,SETUP WORKDIR
uv run --no-project --with numpy --with tokenizers==0.23.1 python -B exp-quantized-run.py inputs WORKDIR     (after 'run base')
uv run --no-project --with numpy --with tokenizers==0.23.1 python -B exp-quantized-run.py compare WORKDIR
SETUP = base | ADAPTER-STRENGTH-HOW, HOW = separate (W and B(Ax) apart) | exact (W+D in f32) | bf16 (baked) | fp16 (baked, other type)
"""
import csv, importlib.util, pathlib, resource, sys, threading, time
import numpy as np
sys.path.insert(0, "/path/to/inkling-ix/ref")
from ixref import model, ops
HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("xq", HERE / "exp-quantized.py"); xq = importlib.util.module_from_spec(spec); spec.loader.exec_module(xq)
F32 = np.float32
CHAT = [("system", "You are a coding agent working in a terminal. You can use the tools bash, read, edit and grep. Keep changes small and run the tests before you finish."),
        ("user", "The test tests/test_dates.py::test_parse_week fails with ValueError: week must be in 1..53. Find the cause and fix it."),
        ("model", "I will look at the failing test first, then at the function that it calls.\n\n```python\ndef parse_week(text):\n    year, week = text.split('-W')\n    return int(year), int(week) - 1\n```\n\nThe function subtracts one, so week 1 becomes 0. The fix is to return the week as it is written:")]

def tokens():
    from tokenizers import Tokenizer
    t = Tokenizer.from_file("/path/to/models/Inkling-2-Mini-Instruct/tokenizer.json")
    s = "".join(f"<|message_{r}|><|content_text|>{x}" + ("<|end_message|>" if r != "model" else "") for r, x in CHAT)
    return np.array(t.encode(s, add_special_tokens=False).ids)

class Apart:  # x @ w.T  ->  x @ W.T + (x @ A.T) @ B.T * factor
    __array_ufunc__ = None
    def __init__(self, W, parts): self.W, self.parts = W, parts
    @property
    def T(self): return self
    def __rmatmul__(self, x):
        y = x @ self.W.T
        for A, B, f in self.parts: y = y + (x @ A.T) @ B.T * F32(f)
        return y

def change(ad, name, strength, l, p):
    parts = [(*xq.factors(ad[n], l, p), 2 * strength / (6 if name == "mean6" else 1)) for n in (xq.NAMES if name == "mean6" else [name])]
    return parts, sum(F32(f) * (B @ A) for A, B, f in parts)

class Wrapped:
    def __init__(self, w, setup):
        self.w, self.raw, self.cache = w, w.raw, {}
        self.name, s, self.how = setup.split("-"); self.s = float(s); self.ad = xq.adapters()
    def __call__(self, k):
        p = k.split(".")
        if len(p) != 7 or p[4] != "attn" or p[5] not in xq.PROJ: return self.w(k)
        if k not in self.cache:  # baked weights are kept in 2 bytes, the other setups are rebuilt at every visit
            W = self.w(k); parts, D = change(self.ad, self.name, self.s, int(p[3]), p[5])
            if self.how == "separate": return Apart(W, parts)
            if self.how == "exact": return W + D
            self.cache[k] = xq.bf_bits(W + D) if self.how == "bf16" else (W + D).astype(np.float16)
        c = self.cache[k]
        return xq.widen(c) if self.how == "bf16" else c.astype(F32)

def together(setups, work):
    """Several setups (comma list) at once. Each runs alone, only the expert step is shared, so every expert is decoded once."""
    names = setups.split(","); ids = tokens(); t = time.time(); real = ops.experts; T = len(ids)
    slot, box, me = threading.Barrier(len(names)), {}, threading.local()
    def shared(w, layer, x, e, g, stats=None):
        box[me.i] = (x, e, g)
        if slot.wait() == 0: box["out"] = real(base, layer, *(np.concatenate([box[i][j] for i in range(len(names))]) for j in range(3)))
        slot.wait(); out = box["out"][me.i * T:(me.i + 1) * T]; slot.wait(); return out
    ops.experts = shared; base = model.Weights(xq.BASE)
    def one(i):
        me.i = i
        try:
            m = model.Model.__new__(model.Model); m.log, m.trace, m.at = (lambda *_: None), None, -1; m.w = Wrapped(base, names[i]); np.save(f"{work}/xq-{names[i]}.npy", m.logits(m.hidden(ids)).astype(F32))
        except BaseException: slot.abort(); raise
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(names))]
    [x.start() for x in th]; [x.join() for x in th]
    print(setups, T, "tokens", round(time.time() - t), "s, peak GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 1))

def run(setup, work):
    ids = tokens(); m = model.Model(xq.BASE); t = time.time(); xs = []
    if setup != "base": m.w = Wrapped(m.w, setup)
    else:
        old = ops.linear; real = m.w; last = {}
        class Tap:
            raw = real.raw
            def __call__(self, k): last["k"] = k; return real(k)
        m.w = Tap()
        def linear(x, w):
            p = last["k"].split(".")
            if len(p) == 7 and p[4] == "attn" and p[5] in xq.PROJ: xs.append((m.at, int(p[3]), p[5], x.copy()))
            return old(x, w)
        ops.linear = linear
    y = m.hidden(ids); L = m.logits(y).astype(F32); np.save(f"{work}/xq-{setup}.npy", L)
    if xs:
        assert len(xs) == 48 * 4
        np.savez(f"{work}/xq-inputs.npz", **{f"{a}|{b}|{c}": x for a, b, c, x in xs})
    q = L[np.arange(len(ids) - 1), ids[1:]] - np.logaddexp.reduce(L[:-1].astype(np.float64), -1)
    print(setup, len(ids), "tokens, loss", round(float(-q.mean()), 4), round(time.time() - t), "s")

def inputs(work):
    """Change of each projection's output on real inputs, stored against wanted."""
    z = np.load(f"{work}/xq-inputs.npz"); w, ad, rows = xq.ST(xq.BASE), xq.adapters(), []
    by = {}
    for k in z.files: a, l, p = k.split("|"); by.setdefault((int(l), p), []).append((int(a), z[k]))
    for (l, p), xs in by.items():
        W = xq.widen(np.array(w.raw(f"model.llm.layers.{l}.attn.{p}.weight")))
        for n in xq.NAMES + ["mean6"]:
            for s in (1.0, .5):
                D = change(ad, n, s, l, p)[1]; got = {"bf16": xq.widen(xq.bf_bits(W + D)) - W, "fp16": (W + D).astype(np.float16).astype(F32) - W}
                for at, x in xs:
                    base, want = x @ W.T, x @ D.T; nn = float(np.linalg.norm(want))
                    r = dict(visit=at, layer=l, proj=p, adapter=n, strength=s, output_change_vs_base=nn / float(np.linalg.norm(base)),
                             output_rounding_vs_change=float(np.linalg.norm(xq.widen(xq.bf_bits(base + want)) - (base + want))) / nn)
                    for h, G in got.items():
                        y = x @ G.T; r[f"{h}_kept"] = float(np.vdot(y, want)) / nn**2; r[f"{h}_error"] = float(np.linalg.norm(y - want)) / nn
                    rows.append(r)
    xq.save("exp-quantized-inputs.csv", rows)
    xq.table(rows, ["adapter", "strength"], ["output_change_vs_base", "bf16_kept", "bf16_error", "fp16_kept", "fp16_error", "output_rounding_vs_change"])

def compare(work):
    ids = tokens(); rows = []; P = {f.stem[3:]: f for f in sorted(pathlib.Path(work).glob("xq-*.npy"))}
    def lp(n): L = np.load(P[n]).astype(np.float64); return L - np.logaddexp.reduce(L, -1)[:, None]
    base = lp("base")
    for n in P:
        if n == "base": continue
        ref = lp("-".join(n.split("-")[:2] + ["exact"])); q = lp(n)
        kl = lambda a, b: (np.exp(a) * (a - b)).sum(-1)
        c = lambda a: a - a.mean(-1, keepdims=True)
        want, got = c(ref - base), c(q - base)
        rows.append(dict(setup=n, tokens=len(ids), kl_base_to_exact_mean=kl(ref, base).mean(), kl_from_exact_mean=kl(ref, q).mean(), kl_from_exact_max=kl(ref, q).max(), kl_from_exact_median=float(np.median(kl(ref, q))),
                         logit_change_kept=float((want * got).sum() / (want**2).sum()), logit_change_error=float(np.sqrt(((got - want)**2).sum() / (want**2).sum())),
                         top1_differs_from_exact=int((q.argmax(-1) != ref.argmax(-1)).sum()), top1_base_differs_from_exact=int((base.argmax(-1) != ref.argmax(-1)).sum())))
        print({k: (float(f"{v:.4g}") if not isinstance(v, (str, int)) else v) for k, v in rows[-1].items()})
    xq.save("exp-quantized-logits.csv", [{k: (v if isinstance(v, (str, int)) else float(v)) for k, v in r.items()} for r in rows])

if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
