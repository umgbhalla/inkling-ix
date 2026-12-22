"""Audit complete verification calls. Never sum overlapping timestamp intervals."""

import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics as stats


def stage(s):
    for marker, key in (
        ("projection_up", "expert up"),
        ("projection_down", "expert down"),
        ("unembed", "head"),
        ("argmax", "head"),
        ("head_", "head"),
        ("plan_", "routing + packing"),
        ("route", "routing + packing"),
        ("quant_", "routing + packing"),
        ("swiglu", "routing + packing"),
        ("controller", "controllers"),
        ("pair_norm", "controllers"),
        ("down_weight", "controllers"),
        ("gemm", "dense"),
        ("gemv", "dense"),
        ("attention", "attention + history"),
        ("query_", "attention + history"),
        ("conv_", "attention + history"),
        ("kv_store", "attention + history"),
        ("history", "attention + history"),
        ("attn_res", "residual + norm"),
        ("norm", "residual + norm"),
        ("residual", "residual + norm"),
    ):
        if marker in s:
            return key
    return "other"


def profile(intervals):
    ordered = sorted(intervals)
    times = collections.Counter()
    codec = collections.Counter()
    end = 0
    for lo, hi, s in ordered:
        if lo <= 0 or hi < lo:
            raise ValueError("invalid interval")
        ms = max(0, hi - max(end, lo)) / 1e6
        times[stage(s)] += ms
        if "projection_" in s:
            for kind in ("nvfp4", "mxfp8"):
                if "expert_" + kind in s:
                    codec[kind] += ms
        end = max(hi, end)
    total = sum(times.values())
    if not ordered or total <= 0:
        raise ValueError("no measurable intervals")
    return {
        "stages_ms": dict(times),
        "expert_formats_ms": dict(codec),
        "union_ms": total,
        "span_ms": (end - ordered[0][0]) / 1e6,
        "expert_fraction": (times["expert up"] + times["expert down"]) / total,
    }


def model_experts(width, visit_bytes, tile_bytes):
    # Previous controls on the same machine, from hyperion-evidence-df804da/controls.csv.
    # Median of the largest three reads in GB/s and scalar FP32 FMA in TFLOP/s.
    stream, scalar = 481.6426027502692, 5.7448152879262455
    useful_ops = 2 * 48 * 8 * width * 2304 * (2304 + 1152)
    return dict(
        visit_bytes=visit_bytes,
        tile_bytes=tile_bytes,
        dot_ops=useful_ops,
        read_ms=visit_bytes / (stream * 1e6),
        split_read_ms=tile_bytes / (stream * 1e6),
        dot_ms=useful_ops / (scalar * 1e9),
        optimistic_ms=max(visit_bytes / (stream * 1e6), useful_ops / (scalar * 1e9)),
    )


def routes(rows, n):
    if len(rows) != 48 or set(rows) != set(range(48)):
        raise ValueError("incomplete visits")
    freq = collections.Counter()
    classes = collections.Counter()
    layers = collections.defaultdict(set)
    overlap = opportunities = retained = 0
    visit_bytes = tile_bytes = 0
    elements = 2304 * (2304 + 1152)
    for v, values in rows.items():
        if len(values) != 8 * n or min(values) < 0 or max(values) >= 128:
            raise ValueError(f"bad route {v}")
        if any(len(set(values[t * 8 : t * 8 + 8])) != 8 for t in range(n)):
            raise ValueError(f"duplicate selection {v}")
        physical = v if v < 6 else (6 + (v - 6) % 12 if v < 42 else v - 24)
        layers[physical].update(values)
        # Codes and per-block scales. NVFP4 has one additional FP32 amax
        # for each projection. Omit shared denominators and activation traffic.
        payload = elements * 9 // 16 + 8 if physical < 20 else elements * 33 // 32
        if 18 <= v < 42:
            previous = rows[v - 12]
            overlap += len(set(previous).intersection(values))
            opportunities += len(set(values))
            for start in range(0, 8 * n, 8):
                retained += len(set(values[start : start + 8]).intersection(previous[start : start + 8]))
        for count in collections.Counter(values).values():
            freq[count] += 1
            visit_bytes += payload
            while count > 0:
                classes[min(count, 4)] += 1
                tile_bytes += payload
                count -= 4
    return dict(
        assignments=48 * 8 * n,
        distinct_per_visit=sum(freq.values()) / 48,
        visit_experts=sum(freq.values()),
        layer_experts=sum(map(len, layers.values())),
        repeat_visit_share=overlap / opportunities,
        same_token_share=retained / (24 * 8 * n),
        users=dict(sorted(freq.items())),
        jobs=dict(sorted(classes.items())),
        estimates=model_experts(n, visit_bytes, tile_bytes),
    )


def read(path):
    lines = path.read_text().splitlines()
    if not lines or lines[-1] != "finished" or any(line.startswith("mismatch") for line in lines):
        raise ValueError(f"incomplete trial {path}")
    meta = path.with_suffix(".meta").read_text()
    clean = meta.split()[2] == "clean=1"
    if "leases=cpu,gpu,mem" not in meta or "on_ac=1" not in meta:
        raise ValueError("unexpected lease or power")
    heat = path.with_suffix(".therm").read_text().splitlines()
    if not heat or any(row.split()[1] != "0" for row in heat):
        raise ValueError("thermal check failed")
    setup = next(line.split() for line in lines if line.startswith("setup "))
    if setup[-3] != "true" or setup[-1] not in {"ab", "profile", "layers"}:
        raise ValueError("missing feature captures")
    times, hashes, iv, rs = {}, {}, collections.defaultdict(list), collections.defaultdict(dict)
    current = None
    layers = collections.defaultdict(dict)
    observations = collections.defaultdict(set)
    for line in lines:
        f = line.split()
        if not f:
            continue
        if f[0] == "profile":
            current = int(f[2])
        elif f[0] == "interval":
            iv[current].append((int(f[2]), int(f[3]), f[4]))
        elif f[0] == "route":
            if int(f[2]) in rs[int(f[1])]:
                raise ValueError("repeated visit")
            rs[int(f[1])][int(f[2])] = list(map(int, f[3].split(",")))
        elif f[0] == "layer":
            n, tag, visit = int(f[1]), f[2], int(f[3])
            if visit in layers[n, tag]:
                raise ValueError("repeated layer")
            layers[n, tag][visit] = f[4]
        elif f[0] == "state":
            key = int(f[1])
            if f[3] in observations[key, f[2]]:
                raise ValueError("repeated state")
            if len(f[4]) != 64 or len(f[5].split(",")) != key:
                raise ValueError("bad digest or picks")
            observations[key, f[2]].add(f[3])
            value = (f[4], f[5])
            if hashes.setdefault(key, value) != value:
                raise ValueError("state mismatch")
        elif f[0] == "time":
            k = (int(f[1]), int(f[3]), f[2])
            if k in times or any(not math.isfinite(float(z)) or float(z) <= 0 for z in f[4:7]):
                raise ValueError(line)
            times[k] = tuple(map(float, f[4:7]))
    if not hashes:
        raise ValueError("no state records")
    stages = {n: {**profile(iv[n]), **routes(rs[n], n)} for n in iv}
    if any(observations[n, arm] != {"warm", "audit"} for n, r, arm in times):
        raise ValueError("missing per-arm state comparison")
    for (n, tag), visits in list(layers.items()):
        if set(visits) != set(range(48)) or visits != layers[n, "base"]:
            raise ValueError("expert output mismatch or incomplete layer pass")
    if setup[-1] == "layers" and not layers:
        raise ValueError("no visitation trace")
    if setup[-1] == "ab" and not times:
        raise ValueError("no timing")
    if setup[-1] == "profile" and not stages:
        raise ValueError("no stages")
    if setup[-1] == "profile" and not (set(stages) == set(hashes) == set(rs)):
        raise ValueError("incomplete diagnostic")
    if setup[-1] == "layers" and set(layers) != set(observations):
        raise ValueError("incomplete layer pass")
    if setup[-1] == "ab":
        repeats = {r for n, r, arm in times}
        expected = {(n, r, arm) for n, arm in observations for r in repeats}
        if set(times) != expected or repeats != set(range(len(repeats))):
            raise ValueError("incomplete timed block")
        if any((n, "base") not in observations for n in hashes):
            raise ValueError("missing reference")
    sample = []
    for (n, r, arm), (wall, gpu, enc) in times.items():
        bw, bg, be = times[n, r, "base"]
        sample.append(
            dict(
                run=path.stem,
                clean=clean,
                prompt_len=int(setup[-5]),
                order=int(setup[-2]),
                width=n,
                repeat=r,
                arm=arm,
                wall=wall,
                gpu=gpu,
                encode=enc,
                base_encode=be,
                residual=wall - gpu,
                wall_saved_ms=bw - wall,
                wall_saved=100 * (1 - wall / bw),
                gpu_saved=100 * (1 - gpu / bg),
                sha256=hashes[n][0],
            )
        )
    return sample, dict(
        clean=clean,
        setup=setup,
        states=hashes,
        stages=stages,
        layer_comparisons=sum(len(v) for (n, tag), v in layers.items() if tag != "base"),
    )


def analyze(folder):
    rows, records = [], {}
    for path in sorted((folder / "raw").glob("ixnv-*.out")):
        if not path.with_suffix(".meta").exists() or "setup Apple" not in path.read_text():
            continue
        sample, info = read(path)
        records[path.stem] = info
        rows.extend(sample)
    (folder / "stages.json").write_text(json.dumps(records, indent=2) + "\n")
    if not rows:
        return records, []

    def write(name, table):
        with (folder / name).open("w") as out:
            w = csv.DictWriter(out, list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)

    write("pairs.csv", rows)
    agg = []
    for width, arm in sorted(set((r["width"], r["arm"]) for r in rows)):
        include = [r for r in rows if r["clean"] and r["width"] == width and r["arm"] == arm]
        if not include:
            continue
        blocks = sorted({r["run"] for r in include})
        out = dict(width=width, arm=arm, n=len(include), blocks=len(blocks))
        for key in ("wall", "gpu", "encode", "residual", "wall_saved_ms", "wall_saved", "gpu_saved"):
            vs = [r[key] for r in include]
            out[key] = stats.median(vs)
            out[key + "_lo"] = min(vs)
            out[key + "_hi"] = max(vs)
            if key.endswith("saved"):
                by_run = [stats.median(r[key] for r in include if r["run"] == b) for b in blocks]
                out[key + "_run_median"] = stats.median(by_run)
                out[key + "_run_lo"] = min(by_run)
                out[key + "_run_hi"] = max(by_run)
        # A sensitivity calculation only. Always retain all valid pairs above.
        slowest = max(include, key=lambda item: item["base_encode"])
        others = [row["wall_saved"] for row in include if row is not slowest]
        out["without_slowest_base_encode_pct"] = stats.median(others) if others else None
        agg.append(out)
    if agg:
        write("summary.csv", agg)
    return records, agg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    records, aggregate = analyze(args.folder)
    for tag, item in records.items():
        for n, b in item["stages"].items():
            print(
                tag,
                n,
                item["clean"],
                round(b["union_ms"], 3),
                round(b["expert_fraction"] * 100, 1),
                round(b["distinct_per_visit"], 2),
                b["jobs"],
            )
    for a in aggregate:
        print(
            a["width"],
            a["arm"],
            a["n"],
            "wall, gpu, paired wall saved %, gpu saved % [M]",
            *(round(a[k], 3) for k in ["wall", "gpu", "wall_saved", "gpu_saved"]),
        )
