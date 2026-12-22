"""Check paired verifier projections, then report warm latency separately by width."""
import re
import sys
from math import isfinite
from pathlib import Path
from statistics import median

PATHS = ("engine", "linear", "mapped", "packed")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse(text, width):
    meta, = [line for line in text.splitlines() if line.startswith("probe=")]
    require("clean=1" in meta.split(), "contaminated")
    require(text.count(f"tokens={width} logits={width * 200058} guard_words={8 * 424064 - width * 200058} "
                       "logits_ids_padding_match [M]") == 1, "missing comparison")
    rows = [{} for _ in range(12)]
    picks, = re.findall(rf"^tokens={width} greedy IDs \[M\] (.+)$", text, re.M)
    ids = list(map(int, picks.split()))
    require(len(ids) == width and all(0 <= token < 200058 for token in ids), "invalid IDs")
    for line in text.splitlines():
        if not line.startswith(f"tokens={width} round="):
            continue
        m = re.fullmatch(r"tokens=\d+ round=(\d+) path=(\w+) gpu_us=([\d.]+) wall_us=([\d.]+) \[M\]", line)
        require(m, "invalid output")
        r, path = int(m[1]), m[2]
        require(r < len(rows) and path in PATHS and path not in rows[r], "unexpected measurement")
        times = float(m[3]), float(m[4])
        require(all(isfinite(t) and t > 0 for t in times), "invalid time")
        rows[r][path] = times
    orders = [tuple(row) for row in rows]
    require(all(len(order) == 4 and orders.count(order) == 3 for order in orders), "incomplete comparison")
    for i in range(4):
        for path in PATHS:
            require(sum(order[i] == path for order in orders) == 3, "unbalanced position")
    pairs = [pair for order in orders for pair in zip(order, order[1:])]
    for a in PATHS:
        for b in PATHS:
            if a != b:
                require(pairs.count((a, b)) == 3, "unbalanced predecessor")
    return ids, rows


def report(file):
    if file.is_dir():
        text = (file / "run-1.meta").read_text() + "\n" + (file / "run-1.out").read_text()
    else:
        text = file.read_text()
    cases = {width: parse(text, width) for width in (4, 8)}
    require(cases[4][0] == cases[8][0][:4], "inconsistent picks across widths")
    for width, (_, rows) in cases.items():
        print(file.name, f"width {width} [M]")
        for j, name in enumerate(("GPU", "wall")):
            times = {k: [r[k][j] for r in rows] for k in PATHS}
            medians = " ".join(f"{k} {median(values):.2f}" for k, values in times.items())
            print(f"  {name} medians us [M] {medians}")
            for variant, control in (("linear", "engine"), ("mapped", "linear"),
                                     ("packed", "mapped"), ("packed", "engine")):
                changes = [100 * (p / b - 1) for p, b in zip(times[variant], times[control])]
                print(f"  {variant} vs {control}, paired % [M] {median(changes):+.2f} "
                      f"range {min(changes):+.2f}..{max(changes):+.2f} faster {sum(d < 0 for d in changes)}/12")
    return cases[8][0]


if __name__ == "__main__":
    results = [report(Path(name)) for name in sys.argv[1:]]
    require(results and all(picks == results[0] for picks in results), "inconsistent or missing files")
