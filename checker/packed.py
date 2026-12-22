"""The 12-bit packed dense kernels give each row the same terms as gemv and wo_conv.

    python3 checker/packed.py engine/build/dense.air engine/build/attention.air engine/build/whole.air

Weights are numbers here, inputs are symbols. Every weight of a row is different, so a weight in the wrong place shows.
That each packed weight comes back unchanged is proved for all values in lean/spec/IxSpec/RowWindow.lean.
Rows: first and last packed pair, first and last raw pair, at the real sizes. Two broken packings must fail.
"""
import random, sys, time
from air import Fault, Memory, Module, constants, disassemble, forget, run_group, show

PAST = 32               # rows of the conv history, common.h

def words(rng, cols, base):
    """One row of bf16 words. With a base: exponents within 16 values of it."""
    if base is None: return rng.sample(range(1 << 16), cols)
    return [(c & 1) << 15 | base + (c >> 1) for c in rng.sample(range(4096), cols)]

def pack(row, base, swap=False):
    """encode of probes/weights/row-window/packing.h: 16 weights in 12 stored words."""
    out = []
    code = lambda w: ((w & 0x7fff) - base) << 1 | w >> 15
    for i in range(0, len(row), 16):
        p, q, r, s = ([code(w) for w in row[i + k:i + k + 4]] for k in (0, 4, 8, 12))
        if swap: p, q = q, p
        out += [a | d << 12 & 0xffff for a, d in zip(p, s)] + [b | (d & 0xf0) << 8 for b, d in zip(q, s)] + [c | (d & 0xf00) << 4 for c, d in zip(r, s)]
    return out

def fill(mem, at, values, width=2):
    for i, v in enumerate(values): mem.cells[at + i * width] = (width, v, False)

def check(old, new, wo, group, cols, rows, packed, pos, wrong=None):
    """Two output rows of one threadgroup. Returns why they differ, or None."""
    rng, name = random.Random(group), "wo_conv" if wo else "gemv"
    data, table, plain = (Memory(n, input=True) for n in ("packed", "map", "W"))
    targets = rng.sample(range(rows), 2)
    for k, target in enumerate(targets):
        row = group * 2 + k; base = rng.randrange(0, 240) << 7 if row < packed else None
        w = words(rng, cols, base); fill(plain, target * cols * 2, w)
        if base is None: fill(data, (packed * (cols // 16) * 12 + (row - packed) * cols) * 2, w)
        else: fill(data, row * (cols // 16) * 24, pack(w, base, wrong == "swapped vectors"))
        fill(table, row * 8, (target, (base or 0) + (128 if wrong == "base off by one" else 0)), 4)
    def run(mod, kernel, weights, args, extra, groups):
        m = {n: Memory(n, input=n != "y") for n in ("x", "hist", "taps", "y")}
        bufs = [(m[n], 0) for n in (("x", "hist", "taps", "y") if wo else ("x", "y"))]
        for g in groups: run_group(mod, kernel, [(weights, 0), *bufs, constants(*args), *extra], 32, lambda tid: (g, tid))
        return m
    a = run(new, "windowed_wo" if wo else "windowed", data, (cols, pos if wo else 1, packed), [(table, 0)], [group])
    b = run(old, name, plain, (cols, pos if wo else 1), [], sorted({t // 2 for t in targets}))
    if set(a["y"].cells) != {t * 4 for t in targets}: return "writes other rows"
    for t in targets:
        for buf, off in (("y", t * 4), *([("hist", (pos % PAST * 2304 + t) * 4)] if wo else [])):
            p, q = a[buf].cells[off][1], b[buf].cells[off][1]
            if p is not q: return f"{buf} of row {t} differs:\n  packed {show(p, 5)[:200]}\n  plain  {show(q, 5)[:200]}"

def main(dense, attention, whole):
    dense, attention, new = (Module(disassemble(p)) for p in (dense, attention, whole)); bad = 0
    for wo, cols, pos in ((False, 2304, 0), (True, 3072, 5)):
        rows, packed = 2304, 1866
        for wrong in (None, "base off by one", "swapped vectors"):
            for what, group in (("first packed pair", 0), ("last packed pair", packed // 2 - 1), ("first raw pair", packed // 2), ("last raw pair", rows // 2 - 1)):
                if wrong and "raw" in what: continue
                forget(); t = time.time()
                try: why = check(attention if wo else dense, new, wo, group, cols, rows, packed, pos, wrong)
                except Fault as e: why = f"fault: {e}"
                ok = (why is None) if not wrong else "differs" in (why or ""); bad += not ok
                print(f"{'windowed_wo' if wo else 'windowed'}, {what}{', ' + wrong if wrong else ''}: "
                      f"{('same' if not wrong else 'caught') if ok else 'WRONG: ' + str(why)}, {time.time() - t:.1f} s", flush=True)
    return bad

if __name__ == "__main__": sys.exit(1 if main(*sys.argv[1:4]) else 0)
