"""Reduce only clean bursts. Gaps never span a rest, a copy check or a prompt."""
import csv
from math import ceil
from pathlib import Path
from statistics import median
import sys


def rows(path):
    text = path.read_text().splitlines()
    assert any(line.startswith("[M] gpu_ms=") and " exact=1 " in line and
               0 < float(line.split()[1].split("=")[1]) < 2000 for line in text), path
    i = next(i for i, row in enumerate(text) if row.startswith(("round,pos,", "step,previous_end_s,")))
    data = list(csv.DictReader(text[i:]))
    for row in data:
        assert None not in row and None not in row.values(), path
        row["burst"] = path.parent.name
    return data


def stats(name, values):
    x = sorted(values)
    if not x:
        print(f"[M] {name} n=0")
        return None
    print(f"[M] {name} n={len(x)} median={median(x):.6f} p90={x[ceil(.9*len(x))-1]:.6f} "
          f"sum={sum(x):.6f} mean={sum(x)/len(x):.6f}")
    return median(x)


def decision(name, value, threshold):
    if value is None:
        print(f"[M] {name} INCONCLUSIVE")
        return
    print(f"[M] {name} ms={value:.6f} limit_ms={threshold} {'KILL' if value < threshold else 'OPEN'}")


def summarize(plain, rounds):
    assert len(plain) == 128
    adjacent = [r for r in rounds if r["next_draft_start_s"]]
    assert len(adjacent) >= 200, "need more adjacent neural rounds"
    print(f"[M] neural={len(rounds)} adjacent={len(adjacent)} bursts={len(set(r['burst'] for r in rounds))}")
    first = float(plain[0]["gap_ms"])
    plain_gaps = [float(r["gap_ms"]) for r in plain]
    stats("plain_all_ms", plain_gaps)
    steady = stats("plain_steady_ms", plain_gaps[1:])
    for key in ("k", "accepted", "kept"):
        stats(key, [int(r[key]) for r in rounds])
    for kind in ("draft", "check"):
        stats(kind + "_gpu_ms", [(float(r[kind+"_end_s"]) - float(r[kind+"_start_s"])) * 1000 for r in rounds])
    cpu = stats("cpu_start_ms", [float(r["cpu_start_ms"]) for r in rounds])
    accept = stats("check_to_draft_ms", [float(r["check_to_draft_ms"]) for r in adjacent])
    stats("draft_to_check_ms", [float(r["draft_to_check_ms"]) for r in rounds])
    stats("round_ms", [float(r["round_ms"]) for r in adjacent])
    stats("both_gaps_ms", [float(r["check_to_draft_ms"]) + float(r["next_draft_to_check_ms"]) for r in adjacent])
    hits = [float(r["draft_to_check_ms"]) for r in rounds if r["prepared"] == "1"]
    misses = [float(r["draft_to_check_ms"]) for r in rounds if r["prepared"] == "0"]
    assert len(hits) + len(misses) == len(rounds)
    hit = stats("prepared_ms", hits)
    miss = stats("miss_ms", misses)
    share = len(misses) / len(rounds)
    cost = share * (miss - hit) if hits and misses else None
    print(f"[M] miss_share={share:.6f}")
    decision("gpu_accept", accept, .25)
    decision("encode_draft", cpu, .1)
    decision("prepare_all", cost, .3)
    decision("first_gap", first, .5)
    decision("steady_gap", steady, .05)


def combine(label):
    root = Path("probes/results/clean")
    clean = []
    for path in sorted(root.glob(label + "-*/run-1.meta")):
        if " clean=1 " not in path.read_text().splitlines()[0]:
            print("[M] excluded", path.parent.name)
        elif "-stock-" not in path.parent.name:
            clean.extend(rows(path.with_suffix(".out")))
    plain = [row for row in clean if "step" in row]
    rounds = [row for row in clean if "round" in row]
    for name, data in (("plain", plain), ("neural", rounds)):
        if data:
            dest = Path("probes/flame/gaps/build") / f"{label}-{name}.csv"
            with dest.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            print("[M]", dest)
    summarize(plain, rounds)


if __name__ == "__main__":
    combine(sys.argv[1])
