#!/usr/bin/env python3
"""Can a LoRA adapter be baked into the stored base weights? CPU only, reads weights only, runs no model.

uv run --no-project --with numpy python -I exp-quantized.py PART      PART = check | bf16 | whatif | experts
Part 'experts' fetches 32 MB or less of one public adapter with range requests (shared factors and experts 0-7 of 7 layers).

D  = strength * (alpha/r) * B @ A           the change the adapter asks for
D' = decode(encode(W + D)) - W              the change that is really stored (W is what the file holds now)
kept  = <D',D>/<D,D>      1 = full size in the wanted direction
error = |D'-D| / |D|      0 = perfect, 1 = as bad as leaving the adapter out
"""
import csv, json, math, pathlib, struct, subprocess, sys, time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
HF = HERE.parent / "hf"
BASE = "/path/to/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
F32 = np.float32
NAMES = ["pi", "opencode", "hermes", "codex", "omp", "dsh"]
PROJ = ["wq_du", "wk_dv", "wv_dv", "wo_ud"]
URL = "https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl/resolve/b228f7dd5d5891615e9f4c1a0da86db6b08839c2/adapter_model.safetensors"


class ST:
    KIND = {"BF16": np.uint16, "F32": F32, "U8": np.uint8, "F8_E4M3": np.uint8}

    def __init__(self, path):
        self.m = np.memmap(path, np.uint8, "r")
        n = struct.unpack("<Q", self.m[:8].tobytes())[0]
        self.h, self.b = json.loads(self.m[8:8 + n].tobytes()), 8 + n

    def raw(self, k, first=None):
        t = self.h[k]; a, b = t["data_offsets"]; shape = t["shape"]
        if first is not None:  # one slice of the leading axis
            step = (b - a) // shape[0]; a, b, shape = a + first * step, a + (first + 1) * step, shape[1:]
        return self.m[self.b + a:self.b + b].view(self.KIND[t["dtype"]]).reshape(shape)


# ---- formats ----
def widen(u): return (u.astype(np.uint32) << 16).view(F32)

def bf_bits(x):  # nearest-even
    u = np.ascontiguousarray(x, F32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

_b = np.arange(256); _e, _m = (_b >> 3) & 15, _b & 7
E4M3 = np.where(_e == 0, _m * 2.0**-9, (8 + _m) * 2.0**(_e - 10.0)); E4M3 = np.where(_b & 128, -E4M3, E4M3).astype(F32)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], F32)

def e4m3(x):
    a = np.abs(x); _, ex = np.frexp(a)
    step = np.ldexp(F32(1), np.maximum(ex - 1, -6) - 3)
    return np.copysign(np.minimum(np.round(a / step) * step, F32(448)), x)

def e2m1(x):
    a = np.minimum(np.abs(x), F32(6))
    step = np.where(a < 2, F32(.5), np.where(a < 4, F32(1), F32(2)))
    return np.copysign(np.round(a / step) * step, x)

def nv_encode(x, amax, denom, scale=None):
    """Value of x after NVFP4 (blocks of 16, E4M3 scale, best of peak/6 and peak/4 by absolute error).
    With scale given, the block scales stay as they are and only the 4-bit codes move."""
    f = F32(amax / denom); bl = x.reshape(-1, 16) / f
    def go(s):
        q = np.where(s > 0, e2m1(bl / np.where(s > 0, s, 1)), 0).astype(F32) * s
        return q, np.abs(q - bl).sum(-1, keepdims=True)
    if scale is not None:
        q, s = go(scale)[0], scale
    else:
        pk = np.abs(bl).max(-1, keepdims=True); s6, s4 = e4m3(pk / F32(6)), e4m3(pk / F32(4))
        (q6, e6), (q4, e4) = go(s6), go(s4); pick = e4 < e6
        q, s = np.where(pick, q4, q6), np.where(pick, s4, s6)
    return (q * f).astype(F32).reshape(x.shape), s

def mx_encode(x, k=None):
    """Value of x after MXFP8 (blocks of 32 in a row, power-of-two scale). k given = scales stay."""
    bl = x.reshape(-1, 32)
    if k is None:
        m, ex = np.frexp(np.abs(bl).max(-1, keepdims=True) / F32(448)); k = np.clip(np.where(m > .5, ex, ex - 1), -127, 127)
    return np.ldexp(e4m3(np.ldexp(bl, -k)), k).astype(F32).reshape(x.shape), k


# ---- measures ----
def score(got, D, A=None):
    """got = D'. A = the adapter's input factor: error left on inputs that the adapter reads."""
    dd = float(np.vdot(D, D)); err = got - D
    r = dict(kept=float(np.vdot(got, D)) / dd, error=math.sqrt(float(np.vdot(err, err)) / dd))
    if A is not None:
        Q, _ = np.linalg.qr(A.T.astype(np.float64)); r["error_adapter_inputs"] = float(np.linalg.norm(err @ Q.astype(F32))) / math.sqrt(dd)
    return r

def packed_rows(bits):
    """Rows the engine can store in 12 bits: exponents within 15 of each other. Same rule as row-window/packing.h."""
    e = (bits >> 7) & 255
    n = int(((e.max(1).astype(int) - e.min(1)) <= 15).sum()); return n - n % 2

def adapters():
    out = {}
    for n in NAMES:
        s = ST(HF / n / "adapter_model.safetensors"); c = json.loads((HF / n / "adapter_config.json").read_text())
        assert c["r"] == 32 and c["lora_alpha"] == 64 and not c["use_rslora"] and not c["use_dora"]
        out[n] = s
    return out

def factors(s, l, p):
    k = f"base_model.model.model.llm.layers.{l}.attn.{p}.lora_"
    return s.raw(k + "A.weight"), s.raw(k + "B.weight")

def cases(ad, l, p, names):
    """name, D at strength 1, input factor. mean6 = plain mean of the six changes."""
    total, As = None, []
    for n in NAMES:
        A, B = factors(ad[n], l, p); D = F32(2) * (B @ A); As.append(A)
        total = D.copy() if total is None else total + D
        if n in names: yield n, D, A
    yield "mean6", total / F32(6), np.concatenate(As)

def save(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

def table(rows, by, cols):
    g = {}
    for r in rows: g.setdefault(tuple(r[b] for b in by), []).append(r)
    print(" | ".join(by + cols + ["n"]))
    for k, v in g.items():
        print(" | ".join(map(str, k)), "|", " | ".join(f"{np.median([r[c] for r in v]):.4g} [{min(r[c] for r in v):.4g}..{max(r[c] for r in v):.4g}]" for c in cols), "|", len(v))


# ---- parts ----
def part_check():
    w = ST(BASE)
    k = [k for k in w.h if k.endswith(tuple(f"attn.{p}.weight" for p in PROJ)) and "visual" not in k]
    print("attention types:", {w.h[x]["dtype"] for x in k}, len(k))
    bad = sum(int((bf_bits(widen(w.raw(x))) != w.raw(x)).sum()) for x in k); print("BF16 round trip, values changed:", bad)
    for l in (0, 6, 10, 17, 19, 20, 23):
        for m in ("w13", "w2"):
            n = tot = sc = 0; tie = True
            for e in range(8):
                W, S, f = expert(w, l, m, e)
                R, s = nv_encode(W, *f) if l < 20 else mx_encode(W)
                n += int((R != W).sum()); tot += W.size; sc += int((s.ravel() != S.ravel()).sum())
                g = 16 if l < 20 else 32; q = S.reshape(W.shape[0] // g, g, -1); tie &= bool((q == q[:, :1]).all())
            print(f"layer {l} {m}: {tot} values, {n} change on re-encode, {sc} block scales differ, scales shared by row groups: {tie}")

def part_bf16():
    w, ad, rows = ST(BASE), adapters(), []; t = time.time()
    for l in range(24):
        for p in PROJ:
            bits = np.array(w.raw(f"model.llm.layers.{l}.attn.{p}.weight")); W = widen(bits); nw = float(np.linalg.norm(W)); pk = packed_rows(bits)
            for n, D1, A in cases(ad, l, p, NAMES):
                for s in (1.0, .5):
                    D = D1 * F32(s); nb = bf_bits(W + D); N = widen(nb)
                    r = dict(layer=l, proj=p, adapter=n, strength=s, change_vs_base=float(np.linalg.norm(D)) / nw, **score(N - W, D, A),
                             values_moved=float((nb != bits).mean()), rows=len(bits), packed_before=pk, packed_after=packed_rows(nb), cols=bits.shape[1])
                    if s == 1: r["not_restored"] = float((bf_bits(N - D) != bits).mean())
                    rows.append(r)
        print("layer", l, round(time.time() - t), "s", flush=True)
    save("exp-quantized-bf16.csv", rows)
    table(rows, ["adapter", "strength"], ["change_vs_base", "kept", "error", "error_adapter_inputs", "values_moved"])
    table(rows, ["proj", "strength"], ["change_vs_base", "kept", "error", "error_adapter_inputs"])
    for n in NAMES + ["mean6"]:
        v = [r for r in rows if r["adapter"] == n and r["strength"] == 1]
        size = lambda k: sum((r["rows"] * 2 - r[k] * .5) * r["cols"] for r in v) / 1e6
        print(n, "12-bit store MB before/after", round(size("packed_before"), 1), round(size("packed_after"), 1), "raw", round(sum(r["rows"] * r["cols"] * 2 for r in v) / 1e6, 1),
              "not restored after add+subtract", round(float(np.mean([r["not_restored"] for r in v])), 4))

def part_whatif():
    """What if attention WERE stored in the expert formats? grid = start from weights already in that format. master = start from the BF16 file."""
    w, ad, rows = ST(BASE), adapters(), []; t = time.time()
    for l in (0, 5, 6, 11, 17, 23):
        for p in PROJ:
            M = widen(np.array(w.raw(f"model.llm.layers.{l}.attn.{p}.weight"))); amax = float(np.abs(M).max())
            nv, nvs = nv_encode(M, amax, 2688.); mx, mxk = mx_encode(M)
            assert (nv_encode(nv, amax, 2688.)[0] == nv).mean() > .999 and (mx_encode(mx)[0] == mx).all()
            for n, D1, A in cases(ad, l, p, ["opencode"]):
                for s in (1.0, .5):
                    D = D1 * F32(s)
                    for fmt, start, got in (("nvfp4", "grid", nv_encode(nv + D, amax, 2688.)[0] - nv), ("nvfp4", "grid, scales fixed", nv_encode(nv + D, amax, 2688., nvs)[0] - nv),
                                            ("nvfp4", "master", nv_encode(M + D, amax, 2688.)[0] - nv), ("mxfp8", "grid", mx_encode(mx + D)[0] - mx), ("mxfp8", "master", mx_encode(M + D)[0] - mx)):
                        rows.append(dict(format=fmt, start=start, layer=l, proj=p, adapter=n, strength=s, change_vs_base=float(np.linalg.norm(D) / np.linalg.norm(M)),
                                         **score(got, D, A), values_moved=float((got != 0).mean())))
        print("layer", l, round(time.time() - t), "s", flush=True)
    save("exp-quantized-whatif.csv", rows)
    table(rows, ["format", "start", "adapter", "strength"], ["change_vs_base", "kept", "error", "error_adapter_inputs", "values_moved"])

def expert(w, l, m, e):
    p = f"model.llm.layers.{l}.mlp.experts.{m}_weight"; c = np.array(w.raw(p, e)); s = np.array(w.raw(p + "_scale", e))
    if l < 20:
        a, d = float(w.raw(p + "_amax")[e]), float(w.raw(p + "_outer_scale_denominator")[0])
        v = np.stack([c & 15, c >> 4], -1).reshape(c.shape[0], -1); x = np.where(v & 8, -E2M1[v & 7], E2M1[v & 7]).astype(F32)
        S = E4M3[s]; return (x.reshape(*s.shape, 16) * S[..., None] * F32(a / d)).reshape(x.shape).astype(F32), S.reshape(-1, 1), (a, d)
    k = s.astype(np.int32) - 127
    return np.ldexp(E4M3[c].reshape(*s.shape, 32), k[..., None]).reshape(c.shape).astype(F32), k.reshape(-1, 1), ()

def fetch(a, b):
    r = subprocess.run(["curl", "-sSfL", "-m", "60", "-r", f"{a}-{b - 1}", URL], capture_output=True, check=True).stdout
    assert len(r) == b - a; return r

def part_experts():
    """A real adapter that also changes the experts (rank 32, alpha 32, so factor 1)."""
    w, rows = ST(BASE), []; t = time.time()
    n = struct.unpack("<Q", fetch(0, 8))[0]; h = json.loads(fetch(8, 8 + n))
    def get(k, cnt):
        i = h[k]; a, b = i["data_offsets"]; step = (b - a) // i["shape"][0]; assert i["dtype"] == "F32"
        return np.frombuffer(fetch(8 + n + a, 8 + n + a + cnt * step), F32).reshape(cnt, *i["shape"][1:])
    for l in (0, 6, 10, 17, 19, 20, 23):
        q = f"language_model.layers.{l}.mlp.experts."
        a1, a3, b2 = (get(q + x, 1)[0] for x in ("w1.lora_A.weight", "w3.lora_A.weight", "w2.lora_B.weight"))
        b1, b3, a2 = (get(q + x, 8) for x in ("w1.lora_B.weight", "w3.lora_B.weight", "w2.lora_A.weight"))
        for e in range(8):
            for m in ("w13", "w2"):
                W, S, f = expert(w, l, m, e)
                if m == "w13":  # rows are interleaved gate, up
                    D1 = np.empty_like(W); D1[0::2] = b1[e] @ a1; D1[1::2] = b3[e] @ a3; A = np.concatenate([a1, a3])
                else: D1, A = b2 @ a2[e], a2[e]
                for s in (1.0, .5):
                    D = D1 * F32(s)
                    if l < 20: opts = [("nvfp4", "new scales", nv_encode(W + D, *f)[0]), ("nvfp4", "scales fixed", nv_encode(W + D, *f, S)[0])]
                    else: opts = [("mxfp8", "new scales", mx_encode(W + D)[0]), ("mxfp8", "scales fixed", mx_encode(W + D, S)[0])]
                    for fmt, how, N in opts:
                        rows.append(dict(format=fmt, encode=how, layer=l, matrix=m, expert=e, strength=s, change_vs_base=float(np.linalg.norm(D) / np.linalg.norm(W)),
                                         **score(N - W, D, A), values_moved=float((N != W).mean())))
        print("layer", l, round(time.time() - t), "s", flush=True)
    save("exp-quantized-experts.csv", rows)
    table(rows, ["format", "encode", "matrix", "strength"], ["change_vs_base", "kept", "error", "error_adapter_inputs", "values_moved"])

if __name__ == "__main__":
    globals()["part_" + sys.argv[1]]()
