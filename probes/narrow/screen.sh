#!/bin/bash
# Supplemental profile only. A conditional head dispatch can have zero groups.
# Sample both choices with the guaranteed pick and retain the stock barriers.
set -euo pipefail
: "$IX_RUN" "$IX_SCRATCH"
cd "$(dirname "$0")/../.."
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
out=$(cd "$1" && pwd -P)
case "$out/" in "$PWD/"*|"$main/"*) exit 2;; esac
test -f "$out/narrow" && test -f "$out/ix.metallib"
test ! -d "$main/probes/.lease/gpu"
mkdir -p "$out/screen"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys
out=Path(sys.argv[1])
s=(out/'ProbeEngine.swift').read_text()
a=s.index('                indirect("head_gather"')
b=s.index('                groups("head_pick"',a)
group=s[a:b]
if group.count("then()")!=2 or 'indirect("head_full_fallback"' not in group:
    raise ValueError("screen grouping changed")
(out/'screen/ScreenEngine.swift').write_text(s[:a]+group.replace('then()', 'enc.memoryBarrier(scope: .buffers)')+s[b:])
PY
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/{Weights,Table,Draft}.swift \
    "$out/screen/ScreenEngine.swift" "$out/CaptureDrafter.swift" probes/narrow/{Profile,Bench}.swift \
    -o "$out/screen/narrow-screen"
shasum -a 256 "$out/screen/ScreenEngine.swift" "$out/screen/narrow-screen"
