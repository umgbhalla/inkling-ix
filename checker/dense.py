"""Every dense chunk kernel gives each token the same terms as gemv.

    python3 checker/dense.py engine/build/dense.air [--quick] [--all]

Runs the first and last tile of each kernel at the real width. --quick uses 512 columns, --all runs every tile.
"""
import sys, time
from air import Module, Memory, disassemble, run_group, show, forget

# kernel: rows and tokens of a tile, threads, how tile position and thread become arguments
MATRIX = lambda threads: (threads, lambda r, t: lambda tid: ((r, t),))
CHAINS = (512, lambda r, t: lambda tid: ((r, t), tid // 32, tid % 32))
THIN = (32, lambda r, t: lambda tid: (r, tid))
KERNELS = {
    "gemm_32": (32, 16, *MATRIX(32)), "gemm_8": (8, 16, *MATRIX(32)),
    "gemm_thin4": (2, 4, *THIN), "gemm_thin8": (2, 8, *THIN),
    "gemm_step": (16, 8, *CHAINS), "gemm_prompt8": (8, 16, *CHAINS), "gemm_prompt32": (32, 16, *CHAINS),
}

def constants(name, *vals):
    m = Memory(name)
    for i, v in enumerate(vals): m.cells[i * 4] = (4, v, False)
    return m

def gemv(mod, cols, rnd, rows, token, stride):
    """row -> term, for one token whose input starts at token * stride."""
    W, x, y = Memory("W", input=True), Memory("x", input=True), Memory("y")
    for g in sorted({r // 2 for r in rows}):
        run_group(mod, "gemv", [(W, 0), (x, token * stride * 4), (y, 0), (constants("args", cols, rnd), 0)], 32, lambda tid: (g, tid))
    return {r: y.cells[r * 4][1] for r in rows}

def check(mod, name, cols, rnd, tile, cache):
    R, T, threads, place = KERNELS[name]; r, t = tile; stride = max(cols, 2304)
    W, x, y = Memory("W", input=True), Memory("x", input=True), Memory("y")
    tokens = (t + 1) * T
    run_group(mod, name, [(W, 0), (x, 0), (y, 0), (constants("args", cols, rnd, stride, tokens), 0)], threads, place(r, t))
    want = {(tok * stride + row) * 4: (tok, row) for tok in range(t * T, (t + 1) * T) for row in range(r * R, (r + 1) * R)}
    if set(y.cells) != set(want): return f"writes {len(y.cells)} cells, expected {len(want)}"
    for off, (tok, row) in want.items():
        if (rnd, tok, row) not in cache:
            for k, v in gemv(mod, cols, rnd, range(r * R // 2 * 2, (r + 1) * R), tok, stride).items(): cache[rnd, tok, k] = v
        if y.cells[off][1] is not cache[rnd, tok, row]:
            return f"token {tok} row {row} differs:\n  chunk {show(y.cells[off][1], 5)[:300]}\n  gemv  {show(cache[rnd, tok, row], 5)[:300]}"
    return None

def main(path, quick, every):
    mod = Module(path if "\n" in path else disassemble(path)); cols = 512 if quick else 2304; bad = 0
    for name, (R, T, *_) in KERNELS.items():
        last = 2304 // R - 1
        tiles = [(r, 0) for r in range(last + 1)] if every else [(0, 0), (last, 1 if name[5:9] != "thin" and name != "gemm_step" else 0)]
        t0, cells, was = time.time(), 0, bad
        for rnd in (1, 0) if quick else (1,):
            for tile in tiles:
                forget(); cache = {}
                why = check(mod, name, cols, rnd, tile, cache); cells += R * T
                if why: bad += 1; print(f"{name} tile {tile} round {rnd}: NOT THE SAME, {why}")
        print(f"{name}: {cells} outputs over {cols} columns, {'same terms as gemv' if bad == was else 'see above'}, {time.time() - t0:.1f} s", flush=True)
    return bad

if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1], "--quick" in sys.argv, "--all" in sys.argv) else 0)
