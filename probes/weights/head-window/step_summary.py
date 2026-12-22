"""Report step deltas from clean paired runs with the engine in both positions.

Write the order explicitly when saving logs: a filename of the form
'v4-packed-base.txt' means the original library is first.
"""
from math import isfinite
from pathlib import Path
import re
from statistics import median
import sys


def need(condition, message):
    if not condition:
        raise ValueError(message)


def paired(text, layout, width, first):
    meta, = [line for line in text.splitlines() if line.startswith("probe=")]
    need("clean=1" in meta.split(), "contaminated")
    need("leases=cpu,gpu,mem" in text.splitlines(), "missing shared lease")
    need(layout in ("linear", "packed") and first in ("base", "new"), "unknown variant")
    marker = f"-v{width}-{layout}-{first}-"
    need(marker in meta.split()[0], "wrong projection, width or order")
    need(f"Matched 14 chunks of {width} tokens, 12 timed pairs [M], head table true" in text,
         "incomplete verification or wrong width")
    need(text.count("Prepared dispatches 14 [M]") == 1, "missing prepared projection")
    setup, = re.findall(rf"^Setup {layout} ([0-9.e+-]+) ms \[M\]$", text, flags=re.M)
    need(float(setup) > 0 and isfinite(float(setup)), "invalid setup time")
    need(text.count("Setup ") == 1, "unexpected second table")
    changes = {}
    for metric in ("GPU", "Wall"):
        arms = [list(map(float, line.split())) for line in
                re.findall(rf"^{metric} ms \[M\] (.+)$", text, flags=re.M)]
        a, b = arms
        need(len(a) == len(b) == 12 and all(t > 0 and isfinite(t) for t in a+b), "missing/invalid samples")
        name = "wall" if metric == "Wall" else "GPU"
        summary, = re.findall(rf"^Median {name} change, second minus first ([+\-0-9.]+) ms \[M\]$", text, flags=re.M)
        # The harness prints the samples and their median rounded separately.
        need(abs(median(y - x for x, y in zip(a, b)) - float(summary)) <= 0.00151, "wrong median")
        base, test = (a, b) if first == "base" else (b, a)
        changes[metric] = [x - y for x, y in zip(test, base)]
    return float(setup), changes


def report(directory):
    for width in (4, 8):
        for layout in ("linear", "packed"):
            for first in ("base", "new"):
                file = directory / f"v{width}-{layout}-{first}.txt"
                setup, deltas = paired(file.read_text(), layout, width, first)
                print(file.stem, f"table load {setup:.1f} ms [M]")
                for metric, samples in deltas.items():
                    print(f"  {metric} delta ms [M] {median(samples):+.3f}, "
                          f"range {min(samples):+.3f}..{max(samples):+.3f}, "
                          f"faster {sum(d < 0 for d in samples)}/12")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("steps"))
