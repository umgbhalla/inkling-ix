"""The rest of the token path: experts, activation rounding, norms, activation, short convs and residuals.

    python3 checker/blocks.py engine/build [PART OF A NAME, or -experts for all but those]

Each check runs the one-token kernels and the chunk kernels on the same symbols and compares every cell they write.
Rounding and routing branch on the data. There, each check follows 8 random choices of branches, not all of them.
"""
import sys, time
from air import Module, Memory, constants, disassemble, forget, launch, show, to_float, PATH

H, S = 2304, 1 << 20          # S: floats between tokens in the chunk buffers
IN = lambda name, **k: Memory(name, input=True, **k)

def same(a, b, name="output"):
    if set(a.cells) != set(b.cells): return len(b.cells), f"{name}: different cells written, {len(a.cells)} and {len(b.cells)}"
    for off in sorted(a.cells):
        x, y = a.cells[off], b.cells[off]
        if x[2] != y[2]: x, y = ((c[0], c[1] if c[2] else to_float(c[1])) for c in (x, y))      # one side stored the bits as an integer
        if x[1] is not y[1]:
            return len(a.cells), f"{name}+{off} differs:\n  chunk  {show(a.cells[off][1], 6)[:700]}\n  single {show(b.cells[off][1], 6)[:700]}"
    return len(a.cells), None

def total(*results):
    return sum(n for n, _ in results), next((w for _, w in results if w), None)

def experts(M, nv, users, count, cols, row_group, name="expert", threads=32, file="moe", rows=None):
    """One tile of the chunk kernel against expert_nvfp4 or expert_mxfp8, for each of its users. name, file, rows: another tile kernel and its rows per threadgroup."""
    codes, scales = IN("codes", bytewise=True), IN("scales", bytewise=True); amax, denom, x, fp8 = IN("amax"), IN("denom"), IN("x"), IN("fp8")
    per_slot, E, kind = int(cols != H), 77, "nvfp4" if nv else "mxfp8"
    items = [t * 8 + t * 3 % 8 for t in range(count)]; items += [items[-1]] * (16 - count)
    a, b = Memory("y"), Memory("y"); w = dict(codes=codes, scales=scales, amax=amax, denom=denom, fp8=fp8)
    rows = rows or (16 if users >= 8 else 8)
    launch(M[file], f"{name}_{kind}_{users}", dict(w, tiles=constants(E, count, *items), x=x, y=a, a=(cols, per_slot, S)), [(row_group, 0)], threads)
    for item in items[:count]:
        t, slot = divmod(item, 8); ids = constants(*[E if k == slot else 5 for k in range(8)])
        g = (slot * H + row_group * rows) // 4
        launch(M["moe"], f"expert_{kind}", dict(w, ids=ids, x=(x, t * S * 4), y=(b, t * S * 4), a=(cols, per_slot)), [(g + i, 0) for i in range(rows // 4)], 32)
    return same(a, b)

def per_token(M, file, name, args, outs, groups, threads, tokens=2):
    """name_chunk with a stride against name, for kernels that treat tokens apart."""
    a, b = {o: Memory(o) for o in outs}, {o: Memory(o) for o in outs}; fixed = {{"w": "w" if file == "stream" else "bias"}[k]: v for k, v in args.items() if k == "w"}
    moving = {k: v for k, v in args.items() if k != "w"}
    launch(M[file], name + "_chunk", {**fixed, **moving, **a, "stride": (S,)}, [(g, t) for t in range(tokens) for g in groups], threads)
    for t in range(tokens):
        at = lambda m: (m, t * S * 4)
        launch(M[file], name, {**fixed, **{k: at(v) for k, v in moving.items()}, **{k: at(v) for k, v in b.items()}}, [(g, 0) for g in groups], threads)
    return total(*(same(a[o], b[o], o) for o in outs))

def attention_output(M, pos, n):
    """gemm_thin4, conv_static and save_history against wo_conv token by token: channels 0 and 1."""
    W, x, w = IN("W"), IN("attn"), IN("w"); ha, hb, wo, ya, yb = IN("hist"), IN("hist"), Memory("wo"), Memory("y"), Memory("y")
    launch(M["dense"], "gemm_thin4", dict(W=W, x=x, y=wo, a=(3072, 1, S, n)), [(0, 0)], 32)
    cells = [(t * H + c, 0) for t in range(n) for c in (0, 1)]
    launch(M["stream"], "conv_static", dict(x=wo, hist=ha, w=w, y=ya, a=(pos, S, n)), cells, 1)
    launch(M["stream"], "save_history", dict(x=wo, hist=ha, a=(pos, S, n, H)), cells, 1)
    for t in range(n): launch(M["attention"], "wo_conv", dict(W=W, x=(x, t * S * 4), hist=hb, w=w, y=(yb, t * S * 4), a=(3072, pos + t)), [(0, 0)], 32)
    return total(same(ya, yb, "y"), same(ha, hb, "hist"))

def block_end(M, pos, n, boundary):
    """sum_experts_chunk, residual and save_history against epilogue token by token."""
    rows, w, P, A = IN("rows"), IN("w"), IN("P"), IN("A"); ha, hb, moe, ma, na, nb = IN("hist"), IN("hist"), Memory("moe"), Memory("moe"), Memory("next"), Memory("next")
    ch = (0, 1, H - 1); cells = [(t * H + c, 0) for t in range(n) for c in ch]
    launch(M["stream"], "sum_experts_chunk", dict(rows=rows, moe=ma, stride=(S,)), [(c, t) for t in range(n) for c in ch], 1)
    launch(M["stream"], "residual", dict(moe=ma, hist=ha, w=w, P=P, A=A, next=na, a=(pos, S, n, boundary)), cells, 1)
    launch(M["stream"], "save_history", dict(x=ma, hist=ha, a=(pos, S, n, H)), cells, 1)
    for t in range(n):
        at = lambda m: (m, t * S * 4)
        launch(M["stream"], "epilogue", dict(rows=at(rows), hist=hb, w=w, P=at(P), A=at(A), next=at(nb), moe=at(moe), F=at(Memory("F")), a=(pos + t, boundary)), [(c, 0) for c in ch], 1)
    return total(same(na, nb, "next"), same(ha, hb, "hist"))

def cases(M):
    for nv in (True, False):
        for users in (2, 4, 8, 16):
            for cols in (H, 1152):
                last = H // (16 if users >= 8 else 8) - 1
                yield f"experts, {'4' if nv else '8'}-bit, tile of {users}, {cols} columns", lambda: total(
                    experts(M, nv, users, users, cols, last), experts(M, nv, users, users - 1, cols, 0))
    yield "4-bit activation rounding, rows of 2,304", lambda: per_token(M, "moe", "quant_nvfp4", dict(x=IN("x")), ("y",), [0], 144)
    yield "4-bit activation rounding, rows of 1,152", lambda: per_token(M, "moe", "quant_nvfp4", dict(x=IN("x")), ("y",), [0, 7], 72)
    yield "8-bit activation rounding", lambda: per_token(M, "moe", "quant_mxfp8", dict(x=IN("x")), ("y",), [0, 1], 32)
    yield "router", lambda: per_token(M, "moe", "route", dict(zeta=IN("zeta"), w=IN("bias")), ("ids", "gamma"), [0], 32)
    yield "expert activation", lambda: per_token(M, "moe", "swiglu", dict(h=IN("h"), gamma=IN("gamma")), ("act",), [0, 35], 256)
    yield "norm", lambda: per_token(M, "stream", "rms_norm", dict(x=IN("x"), w=IN("w")), ("y",), [0], 256)
    yield "controller norms", lambda: per_token(M, "stream", "pair_norm", dict(d=IN("d"), m=IN("m")), ("n",), [0], 256)
    for pos in (0, 5, 30):
        yield f"attention output and conv, positions {pos} to {pos + 3}", lambda: attention_output(M, pos, 4)
        yield f"block end, positions {pos} to {pos + 4}", lambda: total(block_end(M, pos, 5, 0), block_end(M, pos, 5, 1))

if __name__ == "__main__":
    M = {f: Module(disassemble(f"{sys.argv[1]}/{f}.air")) for f in ("dense", "attention", "moe", "stream")}; bad = 0
    only = sys.argv[2] if len(sys.argv) > 2 else ""          # run the checks whose name contains this
    for what, run in cases(M):
        if (what.startswith("experts") if only == "-experts" else only not in what): continue
        t0, n, why, seeds = time.time(), 0, None, range(8) if "rounding" in what or what == "router" else (None,)
        for PATH[0] in seeds:
            forget(); k, w = run(); n += k; why = why or w
        bad += why is not None
        print(f"{what}: {'NOT THE SAME, ' + why if why else f'{n} cells the same'}, {time.time() - t0:.1f} s", flush=True)
    sys.exit(1 if bad else 0)
