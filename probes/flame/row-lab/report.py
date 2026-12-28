"""Summarize recorded expert populations and both orders in each repetition."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "probes/results/clean/FL-wide-warm"


def fields(items):
    return {int(k) if k.isdigit() else k: int(v) for k, v in (entry.split("=") for entry in items)}


def percentile(hist, fraction):
    n = sum(hist.values())
    cumulative = 0
    for size, count in sorted(hist.items()):
        cumulative += count
        if cumulative >= n * fraction:
            return size


def population(hist):
    # Each expert emits zero or more full tiles and at most one remainder.
    stats = Counter()
    for n, count in hist.items():
        assert 0 <= n <= 512 and count > 0
        wide = n//16 + int(n%16 > 8)
        stats["tiles"] += ((n+15)//16)*count
        stats["active"] += (n > 0)*count
        stats["wide"] += wide*count
        stats["wide_experts"] += (wide > 0)*count
        stats["wide_users"] += min(n, wide*16)*count
        stats["joins"] += (wide//2)*count
    return stats


def read(path):
    routes, hist, pairs = {}, {}, defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        parts = line.split()
        if line.startswith("ROUTES "):
            routes[int(parts[1])] = fields(parts[2:])
        elif line.startswith("HIST "):
            hist[int(parts[1])] = fields(parts[2:])
        elif line.startswith("PAIR "):
            _, name, order, a, b, delta, bits = parts
            assert bits == "same_bits=1" and abs(float(a) - float(b) - float(delta)) < 1e-6
            pairs[name][order].append(float(delta))
    assert "[M] max_burst_s=" in path.read_text()
    assert set(routes) == set(hist) and set(hist) in ({0}, {0, 4608, 9728})
    assert pairs
    chunk = 512 if "lift" in pairs else 256
    for pos, h in hist.items():
        assert max(h) <= chunk and sum(h.values()) == 44*128 and sum(n*c for n, c in h.items()) == 44*chunk*8
        assert dict(population(h)) == routes[pos]
    return hist, pairs


def describe(pos, h):
    r = population(h)
    counts = [sum(c for n, c in h.items() if lo <= n <= hi)
              for lo, hi in ((0, 0), (1, 8), (9, 16), (17, 24), (25, 31), (32, 63), (64, 512))]
    pct = 100 * (1 - r["wide_users"] / (16*r["wide"]))
    repeats = r["wide"] - r["wide_experts"]
    print(f'[M] pos={pos} populations {counts} p50={percentile(h,.5)} p90={percentile(h,.9)} '
          f'p99={percentile(h,.99)} max={max(h)} active={r["active"]} wide={r["wide"]} '
          f'wide_users={r["wide_users"]} padded={pct:.3f}% wide_extra={repeats} '
          f'all_extra={r["tiles"]-r["active"]} joins={r["joins"]}')
    print(f'[E] wide extra weight GB={repeats*4478976/1e9:.4f} '
          f'pairable GB={r["joins"]*4478976/1e9:.4f}')


def main(folder):
    saved = None
    for run in (1, 2):
        path = folder / f"run-{run}.out"
        meta = path.with_suffix(".meta")
        if not meta.exists() or not path.exists():
            print(f"run={run} missing receipt, excluded")
            continue
        first = meta.read_text().splitlines()[0]
        if " exit=" in first or "[M] max_burst_s=" not in path.read_text():
            print(f"run={run} incomplete, excluded: {first}")
            continue
        clean = " clean=1 " in first
        hist, pairs = read(path)
        if saved is None:
            for pos, h in sorted(hist.items()):
                describe(pos, h)
            saved = hist
        else:
            assert saved == hist, "stock route populations changed"
        for tag in sorted(pairs):
            ab, ba = pairs[tag]["AB"], pairs[tag]["BA"]
            assert len(ab) == len(ba) == 2
            print(f"[M] run={run} clean={int(clean)} {tag} AB_saved={median(ab):.3f} "
                  f"BA_saved={median(ba):.3f} faster={sum(v > 0 for v in ab + ba)}/4")
    if saved is None:
        raise SystemExit("no completed repetitions")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
