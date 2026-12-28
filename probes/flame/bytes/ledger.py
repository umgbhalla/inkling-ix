"""Dispatch and buffer accounting for main's packed Instruct and Red Hat paths.

All sizes, indices and grids are [S] unless marked [E] in README.md.
CPU only. No model payloads are read.
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "engine"
MODELS = Path.home() / "models"
H, VOCAB = 2304, 200058
X = H * 4
LAYERS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
GLOBAL = {5, 11, 17, 23}
BYTES = ["read_weights", "read_kv", "read_act", "read_table", "written"]
FIELDS = ["step", "pos", "index", "visit", "layer", "kernel", "groups", "threads", *BYTES, "floor_us", "estimate"]
POSITIONS = (57, 1150, 1160)
WIDTHS = {"plain": 1, "check4": 4, "check8": 8}
LOOKUP = "the whole FP8 table"  # an expert reads only the entries of its codes
RATE = 510_000  # bytes/us [E]


def ceildiv(a, b):
    return (a + b - 1) // b


class Header:
    def __init__(self, path, prefix=""):
        with path.open("rb") as f:
            raw = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        self.tensors = {
            k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix) and k != "__metadata__"
        }

    def shape(self, name):
        return self.tensors[name]["shape"]

    def size(self, name):
        t = self.tensors[name]
        start, end = t["data_offsets"]
        stride = {"F32": 4, "BF16": 2, "U8": 1, "F8_E4M3": 1}[t["dtype"]]
        assert end - start == math.prod(t["shape"]) * stride, name
        return end - start

    def row(self, name):
        return self.size(name) // self.shape(name)[0]


def packed_layout(build, model, header, kind):
    directory = build / kind
    lanes = kind == "lanes"
    receipt = json.loads((directory / "ready.json").read_text())
    for key, stamp in receipt["files"].items():
        stat = (model if key == "model" else directory / key).stat()
        assert [
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            *divmod(stat.st_mtime_ns, 10**9),
            *divmod(stat.st_ctime_ns, 10**9),
        ] == stamp, f"stale packed receipt: {key}"
    layout = {}
    offset = index = 0
    for matrix in receipt["matrices"]:
        name, p = matrix["name"], matrix["packed"]
        r, c = header.shape(name)
        assert (r, c, offset, index) == tuple(matrix[k] for k in ("rows", "cols", "compact", "map"))
        assert 0 <= p <= r and p % (16 if lanes else 2) == 0
        # lane_step loads all bases before choosing packed or raw fragments.
        layout[name] = ((2 * r - p // 2) * c, 8 * r if lanes else 4 * (r + p))
        offset += layout[name][0]
        index += 8 * r
    assert receipt["version"] == (2 if lanes else 1) and len(layout) == 144
    assert offset == receipt["files"]["weights"][2] and index == receipt["files"]["map"][2]
    return layout


def recorded(width):
    path = ROOT / f"probes/megakernel/ix-metal/routes{width}.txt"
    routes = [list(map(int, row.split(","))) for row in path.read_text().splitlines()]
    assert len(routes) == len(LAYERS)
    for row in routes:
        assert len(row) == 8 * width and min(row) >= 0 and max(row) < 128
        assert all(len(set(row[i : i + 8])) == 8 for i in range(0, len(row), 8))
    return routes


def traced(path, width):
    """Expert picks and head rows of the real step, printed by 'cut ... list'."""
    lines = [line.split() for line in path.read_text().splitlines()]
    routes = [[int(e) for e in p[2].split(",")] for p in lines if len(p) == 3 and p[0] == "ROUTE"]
    shortlist = [[int(k) for k in p[1].split(",")] for p in lines if len(p) == 2 and p[0] == "SHORTLIST"]
    assert len(routes) == len(LAYERS) and all(len(row) == 8 * width for row in routes), "another width"
    assert all(e < 128 for row in routes for e in row)
    assert len(shortlist) == 1 and len(shortlist[0]) == width
    assert min(shortlist[0]) > 0 and (width > 1 or shortlist[0][0] <= 16384), "the head fell back"
    return routes, shortlist[0]


def plan(row):
    # moe.metal short_plan splits five to eight users into two tiles.
    by_expert = defaultdict(list)
    for item, expert in enumerate(row):
        by_expert[expert].append(item)
    classes = {8: [], 4: [], 2: []}
    for items in by_expert.values():
        for i in range(0, len(items), 4):
            tile = items[i : i + 4]
            classes[4 if len(tile) > 2 else 2].append(tile)
    assert sorted(i for tiles in classes.values() for tile in tiles for i in tile) == list(range(len(row)))
    return classes


class Ledger:
    def __init__(self, step, pos, header):
        self.step, self.pos, self.h = step, pos, header
        self.rows = []
        self.visit = self.layer = -1

    def add(self, kernel, groups, threads, *, w=0, kv=0, a=0, table=0, out=0, estimate=""):
        amounts = (w, kv, a, table, out)
        assert groups >= 0 and threads > 0 and min(amounts) >= 0
        fields = (
            self.step,
            self.pos,
            len(self.rows),
            self.visit,
            self.layer,
            kernel,
            groups,
            threads,
            *amounts,
            f"{sum(amounts) / RATE:.9f}",
            estimate,
        )
        self.rows.append(dict(zip(FIELDS, fields)))

    def embed(self, target, n):
        for _ in range(n):
            self.add("embed", H // 256, 256, w=target.row("embed.weight"), a=4, out=X)

    def gemm(self, rows, cols, n, *, table=False):
        assert rows % 16 == 0 and 1 <= n <= 8
        payload = rows * cols * 2
        # Engine.gemv cuts the 64 rows of a controller into eight groups. The drafter has none.
        small = rows == 64
        self.add(
            "gemm_step8" if small else "gemm_step",
            rows // (8 if small else 16),
            512,
            w=0 if table else payload,
            table=payload if table else 0,
            a=8 * cols * 4,
            out=n * rows * 4,
        )


class Target(Ledger):
    def __init__(self, n, pos, header, layout, head, shortlist, keep, trace=None):
        super().__init__("plain" if n == 1 else f"check{n}", pos, header)
        self.n, self.layout, self.head = n, layout, head
        self.keep = keep and n > 1
        if trace:
            self.routes, self.shortlist = traced(trace, n)
        else:
            self.routes, self.shortlist = recorded(n) if n > 1 else None, [shortlist] * n
        self.assumed = "" if trace else "shortlist"
        self.experts = LOOKUP if trace or n == 1 else LOOKUP + ", routes of another text"
        self.chunk = "_chunk" if n > 1 else ""

    def dense(self, name):
        rows, cols = self.h.shape(name)
        size = self.h.size(name)
        assert size == rows * cols * 2
        if self.n > 1:
            if name in self.layout:
                payload, indices = self.layout[name]
                return self.add("lane_step", rows // 16, 512, w=payload, table=indices,
                                a=8 * cols * 4, out=self.n * rows * 4)
            if rows % 16 == 0:
                return self.gemm(rows, cols, self.n)
            assert rows == 24
            return self.add(
                f"gemm_thin{self.n}", rows // 2, 32, w=size, a=self.n * cols * 4, out=self.n * rows * 4
            )
        if name in self.layout:
            size, indices = self.layout[name]
            if name.endswith("wo_ud.weight"):  # reads the attention output and its gate
                taps = self.h.size(self.prefix + "attn_sconv.weight")
                return self.add(
                    "windowed_wo_gated", rows // 2, 32, w=size + taps, table=indices, a=2 * cols * 4 + 3 * X, out=2 * X
                )
            return self.add("windowed", rows // 2, 32, w=size, table=indices, a=cols * 4, out=rows * 4)
        self.add("gemv", rows // 2, 32, w=size, a=cols * 4, out=rows * 4)

    def norm(self, name):
        self.add("rms_norm" + self.chunk, self.n, 256, w=self.h.size(name), a=self.n * X, out=self.n * X)

    def res(self, sources, query, gain=None, pair=0):
        """pair: normalized vectors for the controllers that this mix writes too."""
        queries = self.h.size(query)
        if query.startswith("middle_cycle"):
            queries //= 12
        weights = queries + (self.h.size(gain) if gain else 0)
        kernel = "attn_res_norm" if gain else "attn_res"
        if pair:
            kernel = "message_pair" if queries == 2 * X else "attn_res_pair"
        for _ in range(self.n):
            self.add(kernel, 1, 768, w=weights, a=sources * X, out=queries + pair * X)

    def control(self, names, normed):
        paths = [self.prefix + "controllers." + name + "." for name in names]
        for _ in paths if not normed else ():
            self.add("pair_norm" + self.chunk, self.n, 256, a=2 * self.n * X, out=2 * self.n * X)
        for path in paths:
            self.dense(path + "down_weight")
        for path in paths:
            weights = self.h.size(path + "gain_weight") + self.h.size(path + "forget_weight")
            for _ in range(self.n):
                self.add("controller_up", H // 256, 256, w=weights, a=2 * X + 64 * 4, out=X)

    def save(self, cols):
        count = self.n * cols
        self.add("save_history", count // 256, 256, a=count * 4, out=count * 4)

    def attention(self):
        n, pos, glob = self.n, self.pos, self.layer in GLOBAL
        path = self.prefix + "attn."
        for name in ("wq_du", "wk_dv", "wv_dv", "wr_du"):
            self.dense(path + name + ".weight")
        self.dense(path + "attn_sink_proj.weight")
        if glob:
            for k in "kv":
                self.dense(path + k + "_sconv.weight_proj")
        tap = "static_w" if glob else "weight"
        taps = sum(self.h.size(path + k + "_sconv." + tap) for k in "kv")
        conv = (n + 3) * 2 * 1024 * 4 + (n * 2 * 32 * 4 if glob else 0)
        distances = [min(pos + t + 1, 1024) for t in range(n)]
        lengths = [pos + t + 1 if glob else d for t, d in enumerate(distances)]
        projection = self.h.size(path + "rel_logits_proj.proj") * max(distances) // 1024
        query = self.h.size(path + "q_l2_clip.scale") + self.h.size(path + "rel_l2_clip.scale") + projection
        inputs = n * (3072 + 384) * 4
        q = n * 3072 * 4
        # Single token keeps its current pair in threadgroup memory. Only
        # global attention spills scores. Chunk attention spills all scores.
        if n == 1:
            scores = lengths[0] * 24 * 4 if glob else 0
            wide = lengths[0] >= 128
            self.add(
                "attention_ungated_wide" if wide else "attention_ungated",
                24,
                1024 if wide else 256,
                w=taps + query,
                kv=(lengths[0] - 1) * 4096,
                a=conv + inputs + 24 * 4 + scores,
                out=2 * 1024 * 4 + 4096 + 2 * q + scores,
            )
            self.dense(path + "gate_attn.weight")  # writes the sigmoid
            self.dense(path + "wo_ud.weight")
            return
        self.add("kv_store", 8 * n, 128, w=taps, a=conv, out=n * 4096)
        bias = sum(distances) * 24 * 4
        self.add("query_chunk", 24 * n, 512, w=query, a=inputs, out=q + bias)
        self.dense(path + "gate_attn.weight")
        self.save(1024)
        self.save(1024)
        # A local visit keeps its scores in threadgroup memory.
        scores = sum(lengths) * 24 * 4 if glob else 0
        unique = lengths[0] + n - 1
        self.add(
            "attention_team_global" if glob else "attention_team_local",
            8 * n,
            768,
            kv=unique * 4096,
            a=2 * q + n * 24 * 4 + bias + scores,
            out=q + scores,
        )
        # Projection, conv and history in one. Later tokens find their conv inputs in threadgroup memory.
        payload, indices = self.layout[path + "wo_ud.weight"]
        self.add(
            "lane_step_wo_conv",
            H // 16,
            512,
            w=payload + self.h.size(self.prefix + "attn_sconv.weight"),
            table=indices,
            a=8 * 3072 * 4 + 3 * X,
            out=2 * n * X,
        )

    def quant(self, nv, rows, cols):
        count = rows * cols
        if nv:
            kernel, groups, threads = "quant_nvfp4" + self.chunk, rows, cols // 16
        else:
            kernel, groups, threads = "mx_simd", count // 128, 128
        self.add(kernel, self.n * groups, threads, a=self.n * count * 4, out=self.n * count * 4)

    def expert(self, nv, down, classes):
        path = self.prefix + "mlp.experts." + ("w2" if down else "w13") + "_weight"
        kernel = "expert_" + ("nvfp4" if nv else "mxfp8")
        payload = self.h.row(path) + self.h.row(path + "_scale")
        cols = H // 2 if down else H
        denominator = 0
        if nv:
            payload += self.h.row(path + "_amax")
            denominator = self.h.size(path + "_outer_scale_denominator")
        if self.n == 1:
            self.add(
                kernel,
                8 * H // 4,
                32,
                w=8 * payload + denominator,
                a=32 + cols * 4 * (8 if down else 1),
                table=1024,
                out=8 * X,
                estimate=self.experts,
            )
            return
        for width, tiles in classes.items():
            if self.n <= width // 2:
                continue
            items = [i for tile in tiles for i in tile]
            inputs = len(items) if down else len({i // 8 for i in items})
            meta = 12 + 8 * len(tiles) + 4 * len(items)  # grid, expert/count pairs, active indices
            rows_per_group = 16 if width == 8 else 8
            self.add(
                f"{kernel}_{width}",
                len(tiles) * (H // rows_per_group),
                32,
                w=len(tiles) * payload + (denominator if tiles else 0),
                a=meta + inputs * cols * 4,
                table=1024 if tiles else 0,
                out=len(items) * X,
                estimate=self.experts,
            )

    def moe(self):
        n = self.n
        nv = self.layer < 20
        self.dense(self.prefix + "mlp.gate.weight")
        self.quant(nv, 1, H)
        bias = self.h.size(self.prefix + "mlp.gate.bias")
        classes = None
        if n == 1:
            self.add("route", 1, 32, w=bias, a=128 * 4, out=8 * 8)
        else:  # the picks reach the planner in threadgroup memory
            classes = plan(self.routes[self.visit])
            tiles = sum(map(len, classes.values()))
            estimate = "" if self.experts == LOOKUP else "routes of another text"
            self.add("route_short", 1, max(128, 32 * n), w=bias, a=n * 128 * 4, out=n * 8 * 8 + 48 + 72 * tiles, estimate=estimate)
        self.expert(nv, False, classes)
        self.add("swiglu" + self.chunk, n * 8 * (H // 2) // 256, 256, a=n * (8 * X + 32), out=n * 4 * X)
        self.quant(nv, 8, H // 2)
        self.expert(nv, True, classes)
        taps = self.h.size(self.prefix + "mlp_sconv.weight")
        residuals = 1 if self.layer % 6 == 0 else 2
        if n == 1:
            self.add("epilogue", H // 256, 256, w=taps, a=(8 + 3 + residuals) * X, out=4 * X)
        else:
            self.add("sum_experts_chunk", n * H // 256, 256, a=n * 8 * X, out=n * X)
            self.add("residual", n * H // 256, 256, w=taps, a=(n + 3 + n * residuals) * X, out=n * X)
            self.save(H)

    def heads(self):
        row = self.h.row("unembed.weight")
        n, each = self.n, self.shortlist
        size = self.head["table_bytes"] + VOCAB * 4
        for _ in range(n):
            self.add("head_hnorm", 1, 256, a=X, out=8)
        if n == 1:
            self.add("head_screen5f", VOCAB, 32, table=size, a=X + 4, out=VOCAB * 8)
        else:  # loads eight rows of y at every width
            self.add("head_screen_matrix", ceildiv(VOCAB, 128), 512, table=size, a=8 * X + 4 * n, out=n * VOCAB * 8)
        for _ in range(n):
            self.add("head_reduce_max", 128, 256, a=VOCAB * 4, out=128 * 4 + 12)
        for k in each:
            self.add("head_compact", 128, 256, a=VOCAB * 8 + 128 * 4 + 8, out=4 * k + 4, estimate=self.assumed)
        for k in each:
            self.add("head_gather", k, 32, w=k * row, a=12 + 8 + 4 * k + X, out=4 * k, estimate=self.assumed)
        for _ in range(n):
            self.add("head_full_fallback", 0, 32, a=12)
        for k in each:
            self.add("head_pick", 1, 256, a=12 + 8 * k, out=8, estimate=self.assumed)

    def tap(self):
        if self.keep:
            self.add("draft_keep", self.n * H // 256, 256, a=self.n * X, out=self.n * X)

    def encode(self):
        self.embed(self.h, self.n)
        self.norm("embed_norm.weight")
        self.tap()
        blocks = 0
        for v, layer in enumerate(LAYERS):
            self.visit, self.layer = v, layer
            self.prefix = f"layers.{layer}."
            if layer == 6:
                blocks = 1
            bank = 18 <= v < 42
            glob = layer in GLOBAL
            name = f"attn_res.attn_queries.{layer - 1}"
            # A local bank visit has one stream for its three controllers, so its mixes also write their inputs.
            fold = bank and not glob
            if blocks and not glob and not bank:
                self.res(blocks + 1, name, self.prefix + "attn_norm.weight")
            else:
                if blocks:
                    self.res(blocks + 1, name, pair=3 if fold else 0)
                if bank:
                    self.res(2, "middle_cycle_cross_pass_queries", pair=2)
                    self.res(2, "middle_cycle_cross_pass_kv_queries", pair=2 if fold else 0)
                    self.control(("attn", "k", "v"), fold)
                for stream in "qkv" if glob or bank else "q":
                    gain = stream + "_input_norm.weight" if glob else "attn_norm.weight"
                    self.norm(self.prefix + gain)
            self.attention()
            gain = self.prefix + "mlp_norm.weight"
            # At boundaries A is another source. Else it is added to the
            # last source. Both paths read exactly blocks+2 vectors.
            self.res(blocks + 2, f"attn_res.mlp_queries.{layer}", None if bank else gain, pair=1 if bank else 0)
            if bank:
                self.control(("mlp",), True)
                self.norm(gain)
            self.moe()
            if layer % 6 == 0:
                blocks += 1
            if v in (40, 41, 46):
                self.tap()
        self.visit = self.layer = -1
        self.res(blocks + 1, "attn_res.output_query", "norm.weight")
        self.tap()
        self.heads()
        return self.rows


class Draft(Ledger):
    """Drafter.start, including a configurable pending feature prefix."""

    def dense(self, name, n=8):
        rows, cols = self.h.shape(name)
        assert self.h.size(name) == rows * cols * 2
        self.gemm(rows, cols, n)

    def norms(self, name, n=8):
        for _ in range(n):
            self.add("rms_norm", 1, 256, w=self.h.size(name), a=X, out=X)

    def store(self, path, n=8):
        self.dense(path + "k_proj.weight", n)
        self.dense(path + "v_proj.weight", n)
        self.add("draft_kv", 8 * n, 32, w=self.h.size(path + "k_norm.weight"), a=8192 * n, out=4096 * n)

    def conv(self, name, add):
        # Slot zero skips its previous-row tap and its second delta vector.
        assert self.h.shape(name + ".base_kernel") == [2, 2, H]
        self.add(
            "draft_conv",
            8 * H // 256,
            256,
            w=self.h.size(name + ".base_kernel") // 2,
            a=8 * X * (1 + add) + 15 * 144 * 4,
            out=8 * X,
        )

    def encode(self, target, pending):
        if pending:
            assert 0 < pending <= 8 and (self.pos - pending) // 512 == (self.pos - 1) // 512
            self.dense("fc.weight", pending)
            self.norms("hidden_norm.weight", pending)
            for i in range(3):
                self.layer = i
                self.store(f"layers.{i}.self_attn.", pending)
        self.layer = -1
        self.embed(target, 8)
        for i in range(3):
            self.layer = i
            path = f"layers.{i}."
            for attention in (True, False):
                conv = path + ("attention_conv" if attention else "mlp_conv")
                self.norms(
                    path + ("input_layernorm.weight" if attention else "post_attention_layernorm.weight")
                )
                self.dense(conv + ".kernel_projection.weight")
                self.conv(conv, False)
                if attention:
                    attn = path + "self_attn."
                    self.dense(attn + "q_proj.weight")
                    self.store(attn)
                    q = 8 * 3072 * 4
                    self.add("draft_query", 24 * 8, 32, w=self.h.size(attn + "q_norm.weight"), a=q, out=q)
                    first = max(0, self.pos + 1 - 1024)
                    self.add("draft_attention", 24 * 8, 32, kv=(self.pos + 8 - first) * 4096, a=q, out=q)
                    self.dense(attn + "o_proj.weight")
                else:
                    self.dense(path + "mlp.gate_proj.weight")
                    self.dense(path + "mlp.up_proj.weight")
                    gate = self.h.shape(path + "mlp.up_proj.weight")[0]
                    self.add("draft_silu", 8 * gate // 256, 256, a=8 * gate * 8, out=8 * gate * 4)
                    self.dense(path + "mlp.down_proj.weight")
                self.conv(conv, True)
        self.layer = -1
        self.norms("norm.weight")
        self.dense("candidate_selector.hidden_projection.weight")
        self.gemm(512, H, 8, table=True)
        self.gemm(ceildiv(VOCAB, 16) * 16, 512, 8, table=True)
        buckets = 7 * 1024
        self.add("draft_bucket", buckets // 256, 256, a=7 * VOCAB * 4, out=buckets * 8)
        row = target.row("unembed.weight")
        self.add("draft_exact", buckets, 32, w=buckets * row, a=buckets * 4 + 7 * X, out=buckets * 4, estimate="distinct candidates")
        before = self.h.row("candidate_selector.predecessor_codebook")
        after = self.h.row("candidate_selector.successor_codebook")
        self.add(
            "draft_pick",
            1,
            512,
            w=7 * (16 * (row + after) + before),
            a=buckets * 8 + 7 * (X + 256 * 4) + 4,
            out=7 * 8,
            estimate="distinct candidates",
        )
        return self.rows


def aggregate(rows, keys):
    totals = defaultdict(lambda: dict.fromkeys(["dispatches", "groups", *BYTES], 0))
    for row in rows:
        entry = totals[tuple(row[k] for k in keys)]
        entry["dispatches"] += 1
        for k in ["groups", *BYTES]:
            entry[k] += row[k]
    for key, entry in totals.items():
        size = sum(entry[k] for k in BYTES)
        yield {**dict(zip(keys, key)), **entry, "total": size, "floor_us": f"{size / RATE:.6f}"}


def kv_requests(rows):
    """Compare the union of addresses to loads issued by all query groups."""
    for r in rows:
        if not r["read_kv"]:
            continue
        pos = r["pos"]
        if r["step"] == "draft":
            # Red Hat sliding window and all slots visible to every query.
            lengths = [pos + 8 - max(0, pos + t + 1 - 1024) for t in range(8)]
            copies = 3
        elif r["step"] == "plain":
            lengths = [pos if r["layer"] in GLOBAL else min(pos, 1023)]
            copies = 3
        else:
            tokens = int(r["step"].removeprefix("check"))
            lengths = [pos + t + 1 for t in range(tokens)]
            if r["layer"] not in GLOBAL:
                lengths = [min(1024, length) for length in lengths]
            copies = 1  # the team kernel shares a load across three query heads
        yield {k: r[k] for k in ("step", "pos", "index", "visit", "layer", "kernel", "read_kv")} | {
            "kv_group_load_bytes": sum(lengths) * copies * 4096
        }


def check(rows, taps, routes):
    names = "\n".join(p.read_text() for p in (ENGINE / "kernels").glob("*.metal"))
    exported = set(re.findall(r'kernel void (\w+)|host_name\("(\w+)"\)|(?:EXPERT_TILE|ATTENTION_ONE)\("(\w+)"', names))
    missing = {r["kernel"] for r in rows} - {name for group in exported for name in group}
    assert not missing, missing
    # The reference prorates both shared denominators by top-k / expert count.
    for step, pos in sorted({(r["step"], r["pos"]) for r in rows if r["step"] in WIDTHS}):
        n = WIDTHS[step]
        run = [r for r in rows if r["step"] == step and r["pos"] == pos]
        assert [r["index"] for r in run] == list(range(len(run)))
        assert [r["layer"] for r in run if r["kernel"] in ("route", "route_short")] == LAYERS
        if n == 1:
            nv = [r for r in run if r["kernel"] == "expert_nvfp4"]
            assert len(nv) == 88 and sum(r["read_weights"] for r in nv) - 88 * (4 - 4 * 8 / 128) == 1_576_602_390
            assert sum(r["read_weights"] for r in run if r["kernel"] == "expert_mxfp8") == 262_766_592
        assert all(
            r["groups"] == 0 for r in run if r["kernel"].startswith("expert_") and r["kernel"].endswith("_8")
        )
        expected_taps = [-1, 40, 41, 46, -1] if taps and n > 1 else []
        assert [r["visit"] for r in run if r["kernel"] == "draft_keep"] == expected_taps
        for visit, layer in enumerate(LAYERS):
            dispatches = [r for r in run if r["visit"] == visit]
            expert = [r for r in dispatches if r["kernel"].startswith("expert_")]
            assert sum(r["written"] for r in expert) == 2 * n * 8 * X
            first = 0 if layer in GLOBAL else max(0, pos + 1 - 1024)
            end = pos if n == 1 else pos + n
            assert sum(r["read_kv"] for r in dispatches) == (end - first) * 4096
        if n > 1:
            assert sum(r["kernel"] == "lane_step" for r in run) == 5 * len(LAYERS)
            assert sum(r["kernel"] == "lane_step_wo_conv" for r in run) == len(LAYERS)
            for index, row in enumerate(run):
                if row["kernel"] == "query_chunk":
                    assert row["threads"] == 512 and run[index + 1]["kernel"] == "lane_step"
                    assert run[index + 1]["written"] == n * 3072 * 4
            # Independent check of the planner against expert frequencies.
            for v, route in enumerate(routes[step, pos]):
                expected = sum(ceildiv(route.count(e), 4) for e in set(route))
                groups = sum(r["groups"] for r in run if r["visit"] == v and r["kernel"].startswith("expert_"))
                assert groups == 2 * expected * (H // 8)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=MODELS / "Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
    )
    parser.add_argument(
        "--draft", type=Path, default=MODELS / "Inkling-2-Mini-DFlash2-RedHat/model.safetensors"
    )
    parser.add_argument("--build", type=Path, default=ENGINE / "build-instruct")
    parser.add_argument("--out", type=Path, default=HERE / "build")
    parser.add_argument("--shortlist", type=int, default=1)
    parser.add_argument("--pending", type=int, choices=range(9), default=0)
    parser.add_argument("--no-taps", action="store_true")
    parser.add_argument("--step", choices=WIDTHS, help="only this step")
    parser.add_argument("--pos", type=int, action="append", help="position of the first token, can repeat")
    parser.add_argument("--trace", type=Path, help="output of 'cut ... list' for this --step and --pos: its real picks")
    args = parser.parse_args()
    positions = args.pos or POSITIONS
    if not all(0 <= pos < 4096 for pos in positions):
        parser.error("positions from 4096 on use other attention kernels")
    if args.trace and not (args.step and len(positions) == 1):
        parser.error("--trace belongs to one --step and one --pos")
    if not 1 <= args.shortlist <= 16384:
        parser.error("use the finite, non-overflow head path")
    target = Header(args.model, "model.llm.")
    draft = Header(args.draft)
    packed = packed_layout(args.build, args.model, target, "packed")
    lanes = packed_layout(args.build, args.model, target, "lanes")
    head = json.loads((args.build / "head_table/meta.json").read_text())
    assert (head["D"], head["rows"], head["table_bytes"]) == (H, VOCAB, VOCAB * 72 * 22)
    assert (args.build / "draft_head.bin").stat().st_size == 512 * (H + ceildiv(VOCAB, 16) * 16) * 2
    rows, routes = [], {}
    for pos in positions:
        for step, n in WIDTHS.items():
            if args.step in (None, step):
                layout = packed if n == 1 else lanes
                run = Target(n, pos, target, layout, head, args.shortlist, not args.no_taps, args.trace)
                rows.extend(run.encode())
                routes[step, pos] = run.routes
        if not args.step:
            rows.extend(Draft("draft", pos, draft).encode(target, args.pending))
    check(rows, not args.no_taps, routes)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "bytes.csv", rows)
    write(args.out / "kv.csv", list(kv_requests(rows)))
    write(args.out / "kernels.csv", list(aggregate(rows, ["step", "pos", "kernel"])))
    totals = list(aggregate(rows, ["step", "pos"]))
    write(args.out / "steps.csv", totals)
    for t in totals:
        print(
            "[S] {step} pos={pos} dispatches={dispatches} [E] bytes={total} floor_us={floor_us}".format(**t)
        )


if __name__ == "__main__":
    main()
