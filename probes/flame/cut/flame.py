"""Flame graph and gap table of one step: stage order, leave-one-out costs and bytes joined.

usage: flame.py LIST_OUT BYTES_CSV STEP POS TOTAL_MS OUT_PREFIX LEAVE_OUT...
Writes OUT_PREFIX.csv (one row per dispatch), OUT_PREFIX.svg and OUT_PREFIX.txt (one row per kind of work).
cost: what the step gains when all dispatches of this kind are left out, divided by their number [M].
start, end: the costs laid end to end in stage order [E]. Kernels of one stage run together, so only the part
that lengthens the stage shows. "shared" is the rest of the step: time that no single kernel owns.
gap: cost minus the time its bytes need at 510 GB/s.
"""
import csv, statistics as st, sys
from collections import defaultdict
from html import escape

listing, ledger, step, pos, total, prefix, runs = *sys.argv[1:5], float(sys.argv[5]), sys.argv[6], sys.argv[7:]
work = [(int(p[0]), p[1], int(p[2])) for p in (l.split() for l in open(listing)) if len(p) == 3 and p[0].isdigit()]
rows = [r for r in csv.DictReader(open(ledger)) if r["step"] == step and r["pos"] == pos]
if not any(w[1] == "draft_keep" for w in work):  # listed without a drafter
    rows = [r for r in rows if r["kernel"] != "draft_keep"]
seen, number = defaultdict(list), defaultdict(int)
for f in runs:
    for l in open(f):
        p = l.split()
        if p and p[0] == "LEAVE":
            seen[p[1]].append(float(p[3].split("=")[1]))
for _, name, _ in work: number[name] += 1
missing = [n for n in number if n not in seen and not n.startswith("head_full")]
if missing: sys.exit(f"no cost for {missing}")
def same(w, r): return w[1].split(":")[0] == r["kernel"] and w[2] in (-1, int(r["groups"]))  # -1: an indirect grid
if len(work) != len(rows) or not all(map(same, work, rows)):
    bad = next(((w, r["kernel"], r["groups"]) for w, r in zip(work, rows) if not same(w, r)), None)
    sys.exit(f"the byte table lists other work: {len(work)} and {len(rows)} dispatches, first difference {bad}")
out, t = [], 0.0
for (stage, name, groups), r in zip(work, rows):
    us = max(0.0, st.median(seen[name]) if name in seen else 0) * 1e3 / number[name]
    size = sum(int(r[k]) for k in ("read_weights", "read_kv", "read_act", "read_table", "written"))
    out.append(dict(stage=stage, visit=int(r["visit"]), kernel=name, groups=groups, start_ms=round(t, 5), end_ms=round(t + us / 1e3, 5),
                    cost_us=round(us, 2), bytes=size, gap_us=round(us - size / 510e3, 2)))
    t += us / 1e3
shared = total - t
with open(prefix + ".csv", "w") as f:
    w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)

kinds = defaultdict(lambda: [0, 0.0, 0])
def kind(name): return name.replace(".weight", "").replace("_weight", "")
for r in out:
    k = kinds[kind(r["kernel"])]; k[0] += 1; k[1] += r["cost_us"] / 1e3; k[2] += r["bytes"]
estimated = {kind(w[1]): r["estimate"] for w, r in zip(work, rows) if r["estimate"]}  # bytes that are not exact
size = sum(k[2] for k in kinds.values())
with open(prefix + ".txt", "w") as f:
    f.write(f"{step} at {pos}: {total:.2f} ms [M], {t:.2f} owned by one kernel, {shared:.2f} shared\n")
    f.write(f"{size / 1e9:.2f} GB [S], {size / total / 1e6:.0f} GB/s of 510, floor {size / 510e6:.2f} ms, lost {total - size / 510e6:.2f} ms\n\n")
    f.write(f"{'cost ms':>8} {'floor':>6} {'lost':>6} {'GB/s':>5} {'% of 510':>8} {'calls':>5}  kernel\n")
    for name, (n, ms, b) in sorted(kinds.items(), key=lambda kv: -(kv[1][1] - kv[1][2] / 510e6)):
        rate = f"{b / ms / 1e6:5.0f} {b / ms / 5.1e6:8.0f}" if ms > 0.02 else f"{'-':>5} {'-':>8}"
        f.write(f"{ms:8.3f} {b / 510e6:6.2f} {ms - b / 510e6:6.2f} {rate} {n:5d}  {name}{' [E: ' + estimated[name] + ']' if name in estimated else ''}\n")

def part(v): return "embed" if v < 0 else "prelude" if v < 6 else f"core {(v - 6) // 12 + 1}" if v < 42 else "coda"
last = max(r["visit"] for r in out); W, H, base = 1600, 22, 30
top = [k for k in sorted(kinds.items(), key=lambda kv: -kv[1][1]) if k[1][1] >= 0.05]; TALL = 180 + 16 * len(top)
def color(name, gap, cost):  # orange: waiting, blue: moving bytes
    x = max(0.0, min(1.0, gap / cost)) if cost else 0
    return f"rgb({int(90 + 150 * x)},{int(130 + 20 * x)},{int(220 - 150 * x)})"
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {TALL}" font-family="monospace" font-size="11"><rect width="{W}" height="{TALL}" fill="#fff"/>',
       f'<text x="4" y="16">{step} step at position {pos}, {total:.2f} ms. Blue: the time goes into bytes. Orange: it does not. Bottom row: kernels in order. Hover for numbers.</text>']
def box(a, b, row, fill, name, tip):
    x, w = a / total * W, (b - a) / total * W
    if w <= 0: return
    svg.append(f'<g><title>{escape(tip)}</title><rect x="{x:.2f}" y="{base + row * (H + 2)}" width="{max(w, .2):.2f}" height="{H}" fill="{fill}" stroke="#fff" stroke-width="{.5 if w > 3 else 0}"/>'
               + (f'<text x="{x + 3:.1f}" y="{base + row * (H + 2) + 15}">{escape(name)}</text>' if w > 7 * len(name) + 4 else "") + "</g>")
def group(key, row, fill):
    runs_, a = [], 0
    for i in range(1, len(out) + 1):
        if i == len(out) or key(out[i]) != key(out[a]): runs_.append((a, i)); a = i
    for a, b in runs_:
        s, e, name = out[a]["start_ms"], out[b - 1]["end_ms"], str(key(out[a]))
        box(s, e, row, fill, name, f"{name}: {e - s:.3f} ms")
head = next((i for i in range(len(out) - 1, -1, -1) if out[i]["visit"] == last), 0)
for i, r in enumerate(out): r["part"] = "head" if i > head or (r["visit"] < 0 and i > 20) else part(r["visit"])
box(0, total, 0, "#ddd", "step", f"step: {total:.2f} ms"); box(t, total, 1, "#eee", "shared", f"shared: {shared:.2f} ms")
group(lambda r: r["part"], 1, "#cde"); group(lambda r: r["part"] if r["part"] in ("head", "embed") else f"visit {r['visit']}", 2, "#e4ecd8")
for r in out: box(r["start_ms"], r["end_ms"], 3, color(r["kernel"], r["gap_us"], r["cost_us"]), r["kernel"].split(":")[-1], f"{r['kernel']}, visit {r['visit']}, stage {r['stage']}: {r['cost_us']} us, {r['bytes'] / 1e6:.2f} MB, gap {r['gap_us']} us")
# Second panel: one bar per kind of work. Dark blue: what its bytes need at 510 GB/s. Orange: the rest.
svg.append(f'<text x="4" y="{(y := 158)}">Per kernel, ms. Blue: time its bytes need at 510 GB/s. Orange: the rest.</text>')
for name, (n, ms, b) in top:
    y += 16; w, need = ms * 1100 / top[0][1][1], min(ms, b / 510e6) * 1100 / top[0][1][1]
    svg.append(f'<text x="4" y="{y + 11}">{escape(name)} x{n}</text><rect x="260" y="{y}" width="{need:.1f}" height="13" fill="rgb(90,130,220)"/>'
               f'<rect x="{260 + need:.1f}" y="{y}" width="{w - need:.1f}" height="13" fill="rgb(240,150,70)"/><text x="{264 + w:.1f}" y="{y + 11}">{ms:.2f}</text>')
open(prefix + ".svg", "w").write("\n".join(svg) + "\n</svg>\n")
print(open(prefix + ".txt").read())
