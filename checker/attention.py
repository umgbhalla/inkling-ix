"""A chunk of tokens leaves the same attention outputs and the same caches as the tokens one by one.

    python3 checker/attention.py engine/build/attention.air engine/build/stream.air [--quick]

Chunk:  kv_store, query_chunk, save_history (twice), attention_chunk, as Engine.attentionChunk encodes them.
Single: attention_all, once per token, on the caches the token before left behind.
Both start from the same symbolic caches. Compared: every output, and every cell of the K, V and conv caches.
Scores, biases and queries are scratch and may differ.
"""
import sys, time
from air import Module, Memory, Term, disassemble, dispatch, fconst, mk, show, forget

STRIDE, WINDOW = 1 << 20, 1024
INPUTS = ("kraw", "vraw", "ktap", "vtap", "qraw", "rel", "sink", "gate")
WEIGHTS = ("kw", "vw", "qscale", "rscale", "proj")
CACHES = ("khist", "vhist", "K", "V")

def constants(*vals):
    m = Memory("args")
    for i, v in enumerate(vals): m.cells[i * 4] = (4, v, isinstance(v, Term))
    return (m, 0)

def fresh():
    m = {n: Memory(n, input=True) for n in INPUTS + WEIGHTS + CACHES}
    m.update({n: Memory(n) for n in ("q", "bias", "score", "out")})
    return m

def tau(pos, dynamic):
    # The host scales global visits. A symbol stands for the f32 it passes, whatever its value above 0.
    return fconst(1.0 if pos < 8192 else 1 + (pos - 8191) / 65536) if dynamic else fconst(0.0)

def chunk(attn, stream, pos, n, dynamic, kvs, compact):
    m = fresh(); p = lambda name: (m[name], 0); cap = pos + n
    dispatch(attn, "kv_store", [*map(p, ("kraw", "vraw", "khist", "vhist", "kw", "vw", "ktap", "vtap", "K", "V")),
             constants(pos, int(dynamic), STRIDE)], [t * 8 + k for t in range(n) for k in kvs], 128, lambda g, t: (g, t, t // 32))
    taus = constants(*[tau(pos + t, dynamic) for t in range(n)])
    dispatch(attn, "query_chunk", [*map(p, ("qraw", "rel", "qscale", "rscale", "proj", "q", "bias")), constants(pos, STRIDE), taus],
             [t * 24 + 3 * k + i for t in range(n) for k in kvs for i in range(3)], 128, lambda g, t: (g, t, t // 32))
    for raw, ring in (("kraw", "khist"), ("vraw", "vhist")):
        width, args = 1024, constants(pos, STRIDE, n, 1024)
        cells = [t * width + k * 128 + c for t in range(n) for k in kvs for c in range(128)]
        dispatch(stream, "save_history", [p(raw), p(ring), args], cells, 1, lambda g, t: (g,))
    size, name = (8, "attention_chunk_compact") if compact else (24, "attention_chunk")
    dispatch(attn, name, [*map(p, ("q", "K", "V", "bias", "sink", "gate", "score", "out")), constants(pos, STRIDE, cap, 0 if dynamic else WINDOW)],
             [t * size + k for t in range(n) for k in kvs], 256, lambda g, t: (g, t // 32, t % 32))
    return m

def singles(attn, pos, n, dynamic, kvs):
    m = fresh(); cap = pos + n
    for t in range(n):
        at = lambda name: (m[name], t * STRIDE * 4)
        p, w = pos + t, lambda name: (m[name], 0)
        first = 0 if dynamic else max(0, p + 1 - WINDOW)
        # The engine reuses the front of each input buffer. Here token t reads its own slot, so that the symbols have the same names.
        dispatch(attn, "attention_all", [at("kraw"), at("vraw"), w("khist"), w("vhist"), w("kw"), w("vw"), at("ktap"), at("vtap"), w("K"), w("V"),
                 at("qraw"), at("rel"), w("qscale"), w("rscale"), w("proj"), at("sink"), at("gate"), at("out"), at("q"), at("score"),
                 constants(p, first, cap, int(dynamic), tau(p, dynamic))],
                 [3 * k + i for k in kvs for i in range(3)], 256, lambda g, t: (g, t, t // 32, t % 32))
    return m

def compare(a, b):
    cells = 0
    for name in ("out",) + CACHES:
        A, B = a[name].cells, b[name].cells
        for off in sorted(set(A) | set(B)):
            cells += 1
            if off not in A or off not in B: return cells, f"{name}+{off} is written by one side only"
            x, y = A[off][1], B[off][1]
            if x is not y: return cells, f"{name}+{off} differs:\n  chunk  {show(x, 5)[:600]}\n  single {show(y, 5)[:600]}"
    return cells, None

CASES = [  # what, first position, tokens, global visit
    ("start of the text", 0, 5, False), ("start of the text", 0, 5, True),
    ("window starts to slide", 1022, 4, False), ("cache ring wraps", 1278, 4, False),
    ("keys beyond the distance table", 1022, 5, True),
]

def main(attn_path, stream_path, quick, only=""):
    attn, stream, bad = Module(disassemble(attn_path)), Module(disassemble(stream_path)), 0
    compact = "attention_chunk_compact" in attn.text
    for what, pos, n, dynamic in CASES[:2] if quick else CASES:
        if only not in what: continue
        for c in (False, True) if compact and pos < 10 else (False,):
            forget(); t0 = time.time(); kvs = (0, 7) if pos < 10 else (7,)
            cells, why = compare(chunk(attn, stream, pos, n, dynamic, kvs, c), singles(attn, pos, n, dynamic, kvs)); bad += why is not None
            print(f"{'global' if dynamic else 'local'}, positions {pos} to {pos + n - 1}, {what}{', compact grid' if c else ''}: "
                  f"{'NOT THE SAME, ' + why if why else f'{cells} cells the same'}, {time.time() - t0:.0f} s", flush=True)
    return bad

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    sys.exit(1 if main(a[0], a[1], "--quick" in sys.argv, *a[2:]) else 0)
