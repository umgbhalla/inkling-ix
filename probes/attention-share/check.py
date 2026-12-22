r"""attention_shared against attention_chunk: the same formula in every output cell.

    python3 probes/attention-share/check.py engine/build/attention.air shared.air [PART OF A NAME]

One group of N tokens, 8 apart, and one KV head. checker/attention.py compares attention_chunk with the one-token kernel.
With --broken every case must differ in a formula, not only in the cells written. Give it a copy with the chains shifted by one:

    sed 's/j = g.first\[0\] + sg;/j = g.first[0] + (sg + 1) % 8;/' shared.metal
"""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "checker"))
from air import Fault, Memory, Module, disassemble, dispatch, forget, show
from attention import STRIDE, WINDOW, constants

NAMES = ("q", "K", "V", "bias", "sink", "gate")

def run(mod, name, group, pos, cap, dynamic):
    m = {n: Memory(n, input=True) for n in NAMES}; m.update(score=Memory("score"), out=Memory("out"))
    dispatch(mod, name, [*((m[n], 0) for n in (*NAMES, "score", "out")), constants(pos, STRIDE, cap, 0 if dynamic else WINDOW)],
             [group] if isinstance(group, int) else group, 256, lambda g, t: (g, t // 32, t % 32))
    return m["out"].cells

def compare(old, new, N, pos, dynamic, kv=7):
    cap = pos + 8 * N
    a = run(new, f"attention_shared_{N}", kv, pos, cap, dynamic)                      # block 0: tokens 0, 8, ...
    b = run(old, "attention_chunk", [n * 8 * 24 + kv for n in range(N)], pos, cap, dynamic)
    if set(a) != set(b): return len(b), "different cells written"
    for off in sorted(a):
        if a[off][1] is not b[off][1]: return len(b), f"out+{off} differs:\n  shared {show(a[off][1], 4)[:300]}\n  chunk  {show(b[off][1], 4)[:300]}"
    return len(a), None

CASES = [("start of the text", 0, False), ("start of the text, global", 0, True), ("full window, ring wraps", 1270, False),
         ("global, past the distance table", 1020, True)]

if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--broken"]; broken = len(args) < len(sys.argv) - 1
    old, new = (Module(disassemble(p)) for p in args[:2]); only, bad = (args[2:] + [""])[0], 0
    for N in (2, 4):
        for what, pos, dynamic in CASES:
            name = f"{N} tokens, {what}"
            if only not in name: continue
            forget(); t = time.time()
            try: cells, why = compare(old, new, N, pos, dynamic)
            except Fault as e: cells, why = 0, f"fault: {e}"
            bad += not (why or "").startswith("out+") if broken else why is not None
            print(f"{name}: {why[:400] if why else f'{cells} cells the same'}, {time.time() - t:.0f} s", flush=True)
    sys.exit(bad > 0)
