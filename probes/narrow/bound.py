"""Offline shortest path over captured draft hits. Never reads a live request.

The table is a cost assumption for the replay. A dynamic-programming oracle
gets future hit lengths, not replacement tokens. The last seven outputs use
the same eligibility test as the engine. No copy proposals or timing feedback.
"""

import argparse
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path

# Reported Instruct cost curve from the local Red Hat study, before split.
# Values are integer microseconds for an exact comparison of feasible schedules.
COST = (14260, 20480, 23050, 25230, 28100, 30410, 32630, 35290)
OLD = (15100, 20200, 24000, 27700, 31200, 34500, 38000, 40800)
DRAFT = 2450
EDGES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
RIGHT = (0.24, 0.29, 0.4, 0.42, 0.53, 0.62, 0.71, 0.81, 0.88, 0.92, 0.97)
CASES = ("code", "prose", "tracegsm", "tracemath", "chat")
MODES = (
    "plain",
    "fixed",
    "confidence",
    "reprice",
    "ratio",
    "longest",
    "optimal",
    "free",
    "perfect",
    "perfect_free",
)


def export(source, draft="rh"):
    result = {"source_sha256": {}, "traces": {}}

    def read(name):
        data = (source / name).read_bytes()
        result["source_sha256"][name] = hashlib.sha256(data).hexdigest()
        return data.decode()

    for name in CASES:
        first = int(read(f"c-{name}.p"))
        full = list(map(int, read(f"c-{name}.full").split()))
        if first <= 0 or len(full) - first != 400:
            raise ValueError("unexpected continuation")
        trace = []
        lines = read(f"c-{draft}-{name}.d").splitlines()
        if len(lines) != len(full) - 1:
            raise ValueError("missing predictions")
        for pos, line in enumerate(lines, 1):
            row = line.split()
            if len(row) != 15 or int(row[0]) != pos:
                raise ValueError("invalid draft row")
            if first <= pos < len(full) - 1:
                guesses = list(map(int, row[1:8]))
                conf = list(map(float, row[8:]))
                if any(not 0 <= c <= 1 for c in conf):
                    raise ValueError("invalid confidence")
                hits = 0
                for guess, target in zip(guesses, full[pos + 1 : pos + 8]):
                    if guess != target:
                        break
                    hits += 1
                trace.append([hits, conf])
        result["traces"][name] = trace
    return result


def choose(conf, cost=OLD):
    # Shape of DraftPace.choose with every width pre-encoded. This deliberately
    # isolates the confidence choice from costs of cold encodings or rest periods.
    expected = prob = 1.0
    best = 0
    surplus = 0.0
    for k, c in enumerate(conf, 1):
        prob *= RIGHT[bisect_right(EDGES, c)]
        expected += prob
        saved = cost[0] * expected - cost[k]
        if saved > surplus:
            best, surplus = k, saved
    return best


def rate_choice(conf, cost, draft):
    """Compare expected progress per unit time at every feasible length."""
    expected = prob = 1.0
    scores = [1 / (cost[0] + draft)]
    for k, c in enumerate(conf, 1):
        prob *= RIGHT[bisect_right(EDGES, c)]
        expected += prob
        scores.append(expected / (cost[k] + draft))
    return max(range(len(scores)), key=scores.__getitem__)


def schedule(trace, mode, cost=COST, draft=DRAFT):
    """Return total microseconds, calls, input positions and the chosen path."""
    if mode not in MODES or len(cost) != 8 or min(cost) <= 0 or draft < 0:
        raise ValueError("invalid mode or costs")
    n = len(trace)
    # A state is the number of timed tokens already emitted. Future target
    # history is identical at a given cursor for every acceptance pattern.
    remaining = [0] * (n + 1)
    choice = [None] * n
    for i in reversed(range(n)):
        hits, confidence = trace[i]
        if len(confidence) != 7 or hits < 0 or hits > 7:
            raise ValueError("invalid observation")
        best = (cost[0] + remaining[i + 1], 0, 1, False)
        if mode != "plain" and n - i >= 8:
            if mode == "fixed":
                options = [7]
            elif mode == "confidence":
                options = [choose(confidence)]
            elif mode == "reprice":
                options = [choose(confidence, cost)]
            elif mode == "ratio":
                options = [rate_choice(confidence, cost, draft)]
            elif mode == "longest":
                options = [hits]
            else:
                options = range(1, 8)
            # A confidence policy has already paid for the drafter even if
            # it chooses zero guesses. The longest-match oracle skips a miss.
            if mode in {"fixed", "confidence", "reprice", "ratio"} or (mode == "longest" and hits > 0):
                best = (math.inf, 0, 1, False)
            if mode == "longest" and hits == 0:
                options = []
            for k in options:
                advance = 1 + (k if mode in {"perfect", "perfect_free"} else min(k, hits))
                price = cost[k] + (0 if mode in {"free", "perfect_free"} else draft)
                candidate = (price + remaining[i + advance], k, advance, True)
                best = min(best, candidate)
        remaining[i], k, advance, invoke = best
        choice[i] = (k, advance, invoke)
    path = []
    i = 0
    while i < n:
        k, advance, invoke = choice[i]
        path.append((i, k, advance, invoke))
        i += advance
    if i != n or sum(step[2] for step in path) != n:
        raise ValueError("bad terminal state")
    return remaining[0], len(path), sum(1 + s[1] for s in path), path


def table(data, out):
    out.mkdir(exist_ok=True, parents=True)
    runs = []
    paths = []
    for curve, prices in (("instruct", COST), ("engine_table", OLD)):
        for mode in MODES:
            per = []
            for name in CASES:
                trace = data["traces"][name]
                elapsed, checks, inputs, path = schedule(trace, mode, prices)
                row = dict(
                    curve=curve,
                    mode=mode,
                    case=name,
                    outputs=len(trace),
                    elapsed_us=elapsed,
                    calls=checks,
                    inputs=inputs,
                    drafts=sum(int(x[3]) for x in path),
                )
                per.append(row)
                for cursor, k, advance, invoke in path:
                    paths.append(
                        dict(
                            curve=curve,
                            mode=mode,
                            case=name,
                            cursor=cursor,
                            guesses=k,
                            advance=advance,
                            draft=int(invoke),
                        )
                    )
            total = dict(curve=curve, mode=mode, case="all")
            for key in ("outputs", "elapsed_us", "calls", "inputs", "drafts"):
                total[key] = sum(r[key] for r in per)
            for row in per + [total]:
                row["estimated_tok_s"] = row["outputs"] * 1e6 / row["elapsed_us"]
                runs.append(row)
            print(curve, mode, total["calls"], round(total["estimated_tok_s"], 2), "[E]")
    for name, rows in (("bound.csv", runs), ("paths.csv", paths)):
        with (out / name).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--export", type=Path, help="read the original local calibration dumps")
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    src = args.folder / "hits.json"
    if args.export:
        with src.open("x") as f:
            json.dump(export(args.export), f, separators=(",", ":"))
            f.write("\n")
    table(json.loads(src.read_text()), args.folder)
