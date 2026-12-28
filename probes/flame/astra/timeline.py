"""Turns 'cut ... stop' runs into a timeline: cumulative GPU ms after every stage, and the cost per kind of stage.

usage: timeline.py LIST_OUT OUT_PREFIX STOP_OUT...
A stage's cost is the difference between two medians, so single rows are noisy. The table per kind averages many visits.
"""
import csv, statistics as st, sys
from collections import defaultdict

listing, prefix, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
stages = defaultdict(list)
for line in open(listing):
    p = line.split()
    if len(p) == 3 and p[0].isdigit():
        stages[int(p[0])].append((p[1], int(p[2])))
seen = defaultdict(list)
for f in runs:
    for line in open(f):
        p = line.split()
        if p and p[0] == "STOP":
            seen[int(p[1])].append(float(p[2]))
n = len(stages)
cum = [0.0] + [st.median(seen[k]) for k in range(1, n + 1)]
base = cum[1]
rows, visit = [], -1
def short(names):
    out = []
    for name in names:
        name = name.split(":")[-1].replace(".weight", "").replace("_weight", "")
        if name not in out: out.append(name)
    return " ".join(out)
for k in range(n):
    names = [x[0] for x in stages[k]]
    if any(x.split(":")[-1] in ("wq_du.weight", "wq_dv.weight") for x in names): visit += 1
    rows.append(dict(stage=k, visit=visit, kernels=short(names), groups=sum(x[1] for x in stages[k]),
                     start_ms=round(cum[k], 4), end_ms=round(cum[k + 1], 4), us=round((cum[k + 1] - cum[k]) * 1e3, 2), samples=len(seen[k + 1])))
with open(prefix + ".csv", "w") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
kinds = defaultdict(list)
for r in rows[1:]: kinds[r["kernels"]].append((r["us"], r["groups"]))
total = cum[-1]
with open(prefix + "-kinds.txt", "w") as f:
    def out(s): print(s); f.write(s + "\n")
    out(f"{n} stages, {total:.2f} ms for the whole step, {min(len(v) for v in seen.values())} or more samples per stage")
    out(f"{'ms':>7} {'n':>4} {'mean us':>8} {'+-':>6} {'groups':>7}  stage")
    for k, v in sorted(kinds.items(), key=lambda kv: -sum(x[0] for x in kv[1])):
        us = [x[0] for x in v]; err = st.stdev(us) / len(us) ** .5 if len(us) > 1 else float("nan")
        out(f"{sum(us) / 1e3:7.3f} {len(us):4d} {st.mean(us):8.1f} {err:6.1f} {v[0][1]:7d}  {k}")
