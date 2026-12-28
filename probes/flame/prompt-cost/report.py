"""Join one isolated kernel profile with its own measured routing plan."""
from collections import Counter
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bytes"))
from ledger import GLOBAL, H, LAYERS, MODELS, RATE, ROOT, X, Header, Ledger, Target

N = 256
POSITIONS = (0, 4608, 9728)
WIDTHS = (16, 8, 4, 2)


class Prompt(Target):
    """Use the short-step ledger's visit order with prompt-specific consumers."""

    def __init__(self, header, pos, matrix, plans, measured):
        Ledger.__init__(self, "matrix" if matrix else "exact", pos, header)
        self.n, self.chunk, self.keep = N, "_chunk", False
        self.matrix, self.plans = matrix, plans
        self.paired = "plan_rowpair" in measured
        self.measured = measured
        self.sizes = Counter()
        self.kv_requests = Counter()

    def add(self, kernel, groups, threads, *, w=0, kv=0, a=0, table=0, out=0):
        assert min(w, kv, a, table, out) >= 0
        self.sizes[kernel] += w + kv + a + table + out

    def attention(self):
        # Prompt steps always use separate projection, convolution and
        # history kernels. The short-check ledger fuses those operations.
        glob = self.layer in GLOBAL
        path = self.prefix + "attn."
        for name in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"):
            self.dense(path + name + ".weight")
        if glob:
            for k in "kv":
                self.dense(path + k + "_sconv.weight_proj")
        tap = "static_w" if glob else "weight"
        taps = sum(self.h.size(path + k + "_sconv." + tap) for k in "kv")
        conv = (N + 3) * 2 * 1024 * 4 + (N * 2 * 32 * 4 if glob else 0)
        self.sizes["kv_store"] += taps + conv + N * 4096
        distances = [min(self.pos + t + 1, 1024) for t in range(N)]
        lengths = [self.pos + t + 1 for t in range(N)] if glob else distances
        projection = self.h.size(path + "rel_logits_proj.proj") * max(distances) // 1024
        query = self.h.size(path + "q_l2_clip.scale") + self.h.size(path + "rel_l2_clip.scale") + projection
        q = N * 3072 * 4
        bias = sum(distances) * 24 * 4
        self.sizes["query_chunk"] += query + N*(3072+384)*4 + q + bias
        self.save(1024)
        self.save(1024)
        # Count the union of KV rows for the floor. Report repeated
        # requests by threadgroup separately, before any cache reuse.
        kv = 4096 * (lengths[0] + N - 1)
        if self.matrix:
            kernel = "attention_matrix"
            for group in range(0, 3*N, 8):
                first = 0 if glob else max(0, self.pos + group//3 + 1 - 1024)
                last = self.pos + (group+7)//3
                self.kv_requests[kernel] += (last//8 - first//8 + 1) * 8 * 4096
        else:
            kernel = "attention_chunk_compact" if "attention_chunk_compact" in self.measured else "attention_chunk"
            self.sizes[kernel] += 2 * sum(lengths) * 24 * 4
            self.kv_requests[kernel] += sum(lengths) * 4096
        self.sizes[kernel] += kv + 3*q + N*24*4 + bias
        self.dense(path + "wo_ud.weight")
        self.sizes["conv_static"] += self.h.size(self.prefix + "attn_sconv.weight") + (2*N+3)*X
        self.save(H)

    def dense(self, name):
        rows, cols = self.h.shape(name)
        tile = 32 if rows > 128 and rows % 32 == 0 else 8
        kernel = f"gemm_prompt{tile}"
        if kernel not in self.measured:
            kernel = f"gemm_{tile}"
        self.sizes[kernel] += self.h.size(name) + N * (cols + rows) * 4

    def save(self, cols):
        # Only four rows survive after a chunk longer than the rollback window.
        self.sizes["save_history"] += 2 * 4 * cols * 4

    def res(self, sources, query, gain=None, pair=0):
        if query != "attn_res.output_query":
            super().res(sources, query, gain)

    def control(self, names, normed):
        # Full prompt chunks always run the standalone pair norms.
        super().control(names, normed=False)

    def quant(self, nv, rows, cols):
        kernel = "quant_nvfp4_chunk" if nv else "quant_mxfp8_chunk"
        self.sizes[kernel] += 2 * N * rows * cols * 4

    def heads(self):
        # All three positions are non-final prompt steps.
        pass

    def expert(self, nv, down, classes):
        path = self.prefix + "mlp.experts." + ("w2" if down else "w13") + "_weight"
        payload = self.h.row(path) + self.h.row(path + "_scale")
        if nv:
            payload += self.h.row(path + "_amax")
        for width, (tiles, items, tokens) in zip(WIDTHS, classes):
            assert 0 <= tokens <= min(items, N) and items <= tiles * width
            family = "rowpair" if self.paired and width >= 8 else "expert"
            kernel = f"{family}_{'nvfp4' if nv else 'mxfp8'}_{width}"
            if kernel + "_scale" in self.measured:
                kernel += "_scale"
            # One indirect record. Wide kernels load the padding slots too.
            meta = 12 + 8*tiles + 4*(tiles*width if width >= 8 else items)
            extra = (1024 + (4 if nv else 0)) if tiles else 0
            read = items * X//2 if down else tokens * X
            self.sizes[kernel] += tiles*payload + extra + meta + read + items*X

    def moe(self):
        nv = self.layer < 20
        self.dense(self.prefix + "mlp.gate.weight")
        self.quant(nv, 1, H)
        self.sizes["route_chunk"] += self.h.size(self.prefix + "mlp.gate.bias") + N*(128*4 + 8*8)
        classes = self.plans[self.visit]
        assert sum(x[1] for x in classes) == N*8
        planner = "plan_rowpair" if self.paired else "plan_experts"
        self.sizes[planner] += N*8*4 + (96 if self.paired else 48) + 72*sum(x[0] for x in classes)
        self.expert(nv, False, classes)
        self.sizes["swiglu_chunk"] += N*(12*X + 32)
        self.quant(nv, 8, H//2)
        self.expert(nv, True, classes)
        self.sizes["sum_experts_chunk"] += N*9*X
        residuals = 1 if self.layer % 6 == 0 else 2
        self.sizes["residual"] += self.h.size(self.prefix + "mlp_sconv.weight") + (N*(2+residuals) + 3)*X
        self.save(H)


def parse(path, pos):
    times, plans, step = {}, {}, None
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] != str(pos):
            continue
        if parts[0] == "STEP":
            assert step is None
            step = tuple(map(float, parts[2:]))
        if parts[0] == "TIME":
            assert parts[2] not in times
            times[parts[2]] = float(parts[3])
        if parts[0] == "PLAN":
            v = int(parts[2])
            assert v not in plans and len(parts) == 15
            plans[v] = [tuple(map(int, parts[i:i+3])) for i in range(3, 15, 3)]
    assert step and times and set(plans) == set(range(len(LAYERS))), (path, pos)
    return times, plans, step


def report(model, folder, out):
    h = Header(model, "model.llm.")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["form", "pos", "clean", "step_ms", "split_ms", "kernel", "ms",
                     "bytes", "floor_ms", "gap_ms", "kv_requests_bytes"])
    for exact in (1, 0):
        path = folder / f"FL-cost-exact{exact}" / "run-1.out"
        clean = int(" clean=1 " in path.with_suffix(".meta").read_text().splitlines()[0])
        assert "[M] max_burst_s=" in path.read_text(), path
        for pos in POSITIONS:
            times, plans, step = parse(path, pos)
            p = Prompt(h, pos, not exact, plans, times)
            p.encode()
            assert times.keys() == p.sizes.keys(), (times.keys()-p.sizes.keys(), p.sizes.keys()-times.keys())
            for kernel in sorted(times, key=lambda k: times[k] - p.sizes[k]/(RATE*1000), reverse=True):
                size = p.sizes[kernel]
                floor = size / (RATE*1000)
                writer.writerow([p.step, pos, clean, *[round(x, 4) for x in step], kernel, round(times[kernel], 5),
                                 size, round(floor, 5), round(times[kernel] - floor, 5), p.kv_requests[kernel]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODELS / "Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors")
    parser.add_argument("--receipts", type=Path, default=ROOT / "probes/results/clean")
    args = parser.parse_args()
    report(args.model, args.receipts, sys.stdout)
