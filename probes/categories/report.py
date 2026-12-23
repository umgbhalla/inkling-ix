"""Tables from the runs: kept guesses and speed per kind of text, checks, and the state of the Mac.

usage: report.py MONITOR.jsonl FOLDER [FOLDER ...]    a folder named *again* holds repeats and is only compared
"""
import bisect
import collections
import json
import pathlib
import random
import statistics as st
import sys

monitor = [json.loads(l) for l in open(sys.argv[1])]
runs, again = [], []
for folder in map(pathlib.Path, sys.argv[2:]):
    for f in sorted((folder / "raw").glob("*.json")):
        r = json.loads(f.read_text())
        r.setdefault("ended", f.stat().st_mtime)
        (again if "again" in folder.name else runs).append(r)
at = [m["at"] for m in monitor]


def clocks(r):
    """GPU clock in the busy seconds of a run, without the first one, where the clock still rises."""
    start = r["ended"] - r["tokens"] * r["speed"][1] / 1000 - 5  # the run ends up to 3 s before it is written down
    span = monitor[bisect.bisect(at, start):bisect.bisect(at, r["ended"])]
    return [(m["gpu_freq_mhz"], m["gpu_temp_avg"]) for m in span if m["gpu_active_ratio"] > .5][1:]


def low(r):
    """The Mac held the GPU clock down. Looks at the clock only, never at the speed."""
    f = [c for c, _ in clocks(r)]
    return bool(f) and st.median(f) < 1450


bad = [r["name"] for r in runs + again if not r["clean"] or not r["speed"]]
runs, again = ([r for r in x if r["clean"] and r["speed"]] for x in (runs, again))
slow = [r for r in runs + again if low(r)]
unseen = sum(not clocks(r) for r in runs + again)
runs, again = ([r for r in x if not low(r)] for x in (runs, again))
kept = lambda r: r["copied"][1] + r["neural"][1]  # noqa: E731
guessed = lambda r: r["copied"][2] + r["neural"][2]  # noqa: E731
wall = lambda r: r["tokens"] * r["speed"][1] / 1000  # noqa: E731
steps = lambda r: r["tokens"] - kept(r)  # noqa: E731  every step gives one token of its own plus the kept guesses


def pooled(rs):
    t, s = sum(r["tokens"] for r in rs), sum(map(steps, rs))
    return t / sum(map(wall, rs)), t / s, sum(map(kept, rs)) / max(1, sum(map(guessed, rs))), 1000 * sum(map(wall, rs)) / s


def spread(rs, rng=random.Random(1)):
    """95% range of the pooled speed when whole questions are drawn again."""
    by = collections.defaultdict(list)
    for r in rs:
        by[r["question"]].append(r)
    keys = list(by)
    x = sorted(pooled([r for k in rng.choices(keys, k=len(keys)) for r in by[k]])[0] for _ in range(1000))
    return x[25], x[974]


guess = [r for r in runs if r["guessing"] and "temp" not in r]
print(f"{len(runs)} runs used. Left out: {len(bad)} not clean {bad}, {len(slow)} with a low GPU clock {[r['name'] for r in slow]}. Clock not seen in {unseen}\n")
for mode in ("think", "direct"):
    print(f"## {mode}\n\n| Kind of text | Questions | Tokens per step | Guesses kept | Tokens/s | 95% range |\n|---|---:|---:|---:|---:|---:|")
    groups = collections.defaultdict(list)
    for r in guess:
        if r["mode"] == mode:
            groups[r["category"]].append(r)
    table = sorted(((*pooled(rs), *spread(rs), k, len(rs)) for k, rs in groups.items()), reverse=True)
    for speed, per, share, ms, lo, hi, k, n in table:
        print(f"| {k} | {n} | {per:.2f} | {share:.0%} | {speed:.0f} | {lo:.0f} to {hi:.0f} |")
    if table:
        speed, per, share, ms = pooled([r for rs in groups.values() for r in rs])
        print(f"| **all** | {sum(map(len, groups.values()))} | {per:.2f} | {share:.0%} | {speed:.0f} | |\n")

plain = [r for r in runs if not r["guessing"]]
if plain:
    v = [r["speed"][0] for r in plain]
    print(f"## Without guessing\n\n{len(v)} runs, one per kind: {min(v)} to {max(v)} tokens/s, middle {st.median(v)}")
    twin = {(r["name"]): r for r in guess}
    pairs = [(r, twin[r["name"]]) for r in plain if r["name"] in twin]
    print(f"same tokens as with guessing: {sum(a['ids'] == b['ids'] for a, b in pairs)} of {len(pairs)}; different: {[a['name'] for a, b in pairs if a['ids'] != b['ids']]}")
x, y = [r["tokens"] / steps(r) for r in guess], [r["speed"][0] for r in guess]
if len(x) > 2:
    print(f"tokens per step against tokens/s, {len(x)} runs: r = {st.correlation(x, y):.3f}")
temps = [r for r in runs if "temp" in r]
if temps:
    print("\n## Temperature, same questions\n\n| T | Runs | Tokens per step | Guesses kept | Tokens/s |\n|---|---:|---:|---:|---:|")
    names = {t: {r["name"] for r in temps if r["temp"] == t} for t in {r["temp"] for r in temps}}
    both = set.intersection(*names.values()) & {r["name"] for r in guess}
    for t in (0, *sorted(names)):
        rs = [r for r in (guess if t == 0 else temps) if r["name"] in both and r.get("temp", 0) == t]
        speed, per, share, ms = pooled(rs)
        print(f"| {t} | {len(rs)} | {per:.2f} | {share:.0%} | {speed:.0f} |")
if again:
    twin = {(r["name"], r["guessing"]): r for r in runs if "temp" not in r}
    pairs = [(r, twin[r["name"], r["guessing"]]) for r in again if (r["name"], r["guessing"]) in twin]
    d = [100 * (a["speed"][0] / b["speed"][0] - 1) for a, b in pairs]
    print(f"\n## Repeats\n\n{len(d)} pairs: speed differs by {st.median(map(abs, d)):.1f}% in the middle, {max(map(abs, d)):.1f}% at most; "
          f"same tokens {sum(a['ids'] == b['ids'] for a, b in pairs)}; same kept count {sum(kept(a) == kept(b) for a, b in pairs)}")

print("\n## The Mac while a run was going\n")
own = set()  # other programs also used the GPU between the runs
for r in runs + again + slow:
    own.update(range(bisect.bisect(at, r["ended"] - r["tokens"] * r["speed"][1] / 1000 - 5), bisect.bisect(at, r["ended"])))
seen = [monitor[i] for i in sorted(own) if monitor[i]["gpu_active_ratio"] > .5]
print(f"{len(seen)} seconds with a busy GPU inside a run, of {len(monitor)} seconds watched")
for k, unit in (("gpu_temp_avg", "°C"), ("cpu_temp_avg", "°C"), ("sys_power", "W"), ("gpu_power", "W"), ("ram_gb", "GB"), ("battery_percent", "%")):
    v = sorted(m[k] for m in seen if m[k])
    if v:
        print(f"{k}: middle {st.median(v):.1f}, highest {v[-1]:.1f}, lowest {v[0]:.1f} {unit}")
print("heat states seen:", dict(collections.Counter(m["thermal_state"] for m in seen)))
hot = [m["gpu_freq_mhz"] > 1450 for m in seen if (m["gpu_temp_avg"] or 0) >= 90]
print(f"seconds at 90 °C or more: {len(hot)}, {sum(hot)} of them at full clock")
f = sorted(st.median(c for c, _ in clocks(r)) for r in runs + again if clocks(r))
if f:
    print(f"GPU clock in the {len(f)} runs used where it was seen: {f[0]:.0f} to {f[-1]:.0f} MHz, middle {st.median(f):.0f}")
if slow:
    print("\n## Runs with a low GPU clock\n\n| Run | Clock, MHz | GPU, °C | Tokens/s | ms per step |\n|---|---:|---:|---:|---:|")
    for r in slow:
        c, heat = zip(*clocks(r))
        heat = [h for h in heat if h]
        print(f"| {r['name']} | {min(c):.0f} to {max(c):.0f} | {min(heat, default=0):.0f} to {max(heat, default=0):.0f} | {r['speed'][0]:.0f} | {1000 * wall(r) / steps(r):.1f} |")
