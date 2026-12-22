"""Summarize complete, uncontaminated ixprobe sweep logs."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median

PATHS = ("raw", "raw_pair", "fixed")
POOLS = ("dense", "head")


def read_run(path):
    samples = {}
    complete = set()
    clean = []
    codec_ok = False
    cpu_ok = False
    pool = None
    for line in path.read_text().splitlines():
        if line.startswith("probe="):
            clean.append("clean=1" in line.split())
        elif line.startswith("codec "):
            codec_ok = "mismatches=0" in line.split()
        elif line.startswith("synthetic "):
            cpu_ok = "bitMism=0" in line.split()
        elif line.startswith("pool="):
            pool = line.split()[0].split("=")[1]
        elif line.startswith("round="):
            fields = dict(item.split("=") for item in line.split())
            index = int(fields["round"])
            key = pool, fields["path"], index
            if key in samples:
                raise ValueError(f"{path}: duplicate sample {key}")
            values = float(fields["gpu_us"]), float(fields["wall_us"])
            if not all(isfinite(v) and v > 0 for v in values):
                raise ValueError(f"{path}: invalid time at {key}")
            samples[key] = values
        elif line == "sweep bitMism=0":
            complete.add(pool)
    expected = {(p, k, i) for p in POOLS for k in PATHS for i in range(-4, 9)}
    if (
        clean != [True]
        or not codec_ok
        or not cpu_ok
        or complete != set(POOLS)
        or samples.keys() != expected
    ):
        raise ValueError(f"{path}: contaminated or incomplete sweep")
    return samples


def report(path):
    samples = read_run(path)
    print(path)
    for pool in POOLS:
        medians = {}
        for kernel in PATHS:
            gpu, wall = zip(*(samples[pool, kernel, i] for i in range(9)))
            medians[kernel] = median(gpu)
            print(
                f"{pool:5} {kernel:8} GPU us [M] {median(gpu):.2f} "
                f"range {min(gpu):.2f}..{max(gpu):.2f} wall us [M] {median(wall):.2f}"
            )
        best = min(medians["raw"], medians["raw_pair"])
        print(f"{pool} fixed/best raw [M] {medians['fixed'] / best:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    for log in parser.parse_args().logs:
        report(log)
