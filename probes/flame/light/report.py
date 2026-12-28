"""Recompute paired whole-command contrasts from the coordinator's receipts."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[2] / "results" / "clean"


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def records(directory, allow_dirty):
    for path in sorted(directory.glob("FL-light-*/run-*.out")):
        meta = path.with_suffix(".meta")
        if not meta.exists():
            continue
        clean = fields(meta.read_text().splitlines()[0])["clean"]
        text = path.read_text().splitlines()
        if not text or "[M] complete" not in text[-1] or "exact=pass" not in text[-1]:
            print(f"skip incomplete {path}", file=sys.stderr)
            continue
        if clean != "1" and not allow_dirty:
            print(f"skip dirty {path}", file=sys.stderr)
            continue
        end = fields(text[-1])
        n = int(end["pairs"])
        assert float(end["gpu_us"]) <= 1_000_000 and n >= 4 and n % 2 == 0
        seen = defaultdict(list)
        for line in text:
            if line.startswith("[M] round="):
                r = fields(line)
                key = r["suite"], r["a"], r["b"]
                assert int(r["round"]) == len(seen[key])
                seen[key].append(r)
        for (suite, a, b), rows in seen.items():
            assert len(rows) == n
            delta = [float(r["delta_us"]) for r in rows]
            center = median(delta)
            yield dict(visit=end["visit"], run=path.stem, clean=clean, suite=suite, a=a, b=b, pairs=n,
                       probe=path.parent.name,
                       a_us=median(float(r["a_us"]) for r in rows),
                       b_us=median(float(r["b_us"]) for r in rows),
                       ab_us=median(delta[::2]), ba_us=median(delta[1::2]),
                       delta_us=center, mad_us=median(abs(d-center) for d in delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=RESULTS)
    parser.add_argument("--include-dirty", action="store_true")
    args = parser.parse_args()
    rows = list(records(args.dir, args.include_dirty))
    if not rows:
        sys.exit("No complete receipts")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.4f}" if k.endswith("_us") else v for k, v in row.items()})


if __name__ == "__main__":
    main()
