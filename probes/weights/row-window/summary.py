"""Summarize one ixprobe run. Pair timings within a round, including when
the command order is reversed. Accept a run directory or a saved text log.
"""
from math import isfinite
from pathlib import Path
from statistics import median
import re
import sys

PATHS = ("engine", "mapped", "packed")


def require(value, message):
    if not value:
        raise ValueError(message)


def parse(text):
    metadata = [line.split() for line in text.splitlines() if line.startswith("probe=")]
    require(len(metadata) == 1 and "clean=1" in metadata[0], "expected one clean run")
    require("fixtures=pass words=65536 mixed=pass raw=pass cancellation=pass [M]" in text,
            "incomplete fixture checks")
    require(text.strip().endswith("word_mismatches=0 gemv_mismatches=0 [M]"), "failed or incomplete run")
    info, = [dict(pair.split("=") for pair in line.split()[:-1])
             for line in text.splitlines() if line.startswith("pool=")]
    n = int(info["rows"])
    packed = int(info["packed"])
    require((info["pool"], int(info["matrices"]), n) in {("dense", 144, 261120), ("head", 1, 201024)},
            "unexpected pool")
    require(0 <= packed <= n and packed % 2 == 0, "invalid row count")
    require(int(info["stored_bytes"]) > n * 8 and int(info["raw_bytes"]) > 0, "invalid storage")
    rounds = [{} for _ in range(12)]
    for line in text.splitlines():
        if not line.startswith("round="):
            continue
        m = re.fullmatch(r"round=(\d+) path=(\w+) gpu_us=([\d.]+) wall_us=([\d.]+) \[M\]", line)
        require(m, f"invalid sample {line}")
        i, path = int(m[1]), m[2]
        require(i < len(rounds) and path in PATHS and path not in rounds[i], "extra sample")
        times = float(m[3]), float(m[4])
        require(all(isfinite(t) and t > 0 for t in times), "invalid timing")
        rounds[i][path] = times
    orders = [tuple(r) for r in rounds]
    require(all(len(r) == 3 and orders.count(r) == 2 for r in orders), "missing or unbalanced samples")
    return info, rounds


def report(path):
    if path.is_dir():
        text = (path / "run-1.meta").read_text() + "\n" + (path / "run-1.out").read_text()
    else:
        text = path.read_text()
    info, samples = parse(text)
    saved = 1 - int(info["stored_bytes"]) / int(info["raw_bytes"])
    print(f'{path.name} {info["pool"]} {100*saved:.2f}% fewer stored bytes [M]')
    for j, metric in enumerate(["GPU", "wall"]):
        times = {name: [pair[name][j] for pair in samples] for name in PATHS}
        print(metric, "medians us [M]", *(f"{name} {median(ts):.2f}" for name, ts in times.items()))
        for name in PATHS[:2]:
            changes = [100 * (w / b - 1) for w, b in zip(times["packed"], times[name])]
            wins = sum(x < 0 for x in changes)
            print(f"  packed vs {name}, paired % [M] {median(changes):+.2f}, "
                  f"range {min(changes):+.2f}..{max(changes):+.2f}, faster {wins}/{len(changes)}")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(Path(filename))
