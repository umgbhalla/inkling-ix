#!/bin/bash
# CPU-only build of the sampling-cost probe from current worktree engine sources (no engine edits).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
out="${1:-$root/probes/.bin/sample-cost}"; mkdir -p "$out"
cd "$root/engine"
for f in kernels/*.metal; do
  [ "$(basename "$f")" = "drafter.metal" ] && continue
  xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I kernels -c "$f" -o "$out/$(basename "$f" .metal).air"
done
xcrun metal -O2 -fno-fast-math -ffp-contract=off -Wall -Wno-unused-variable -I kernels -c ../probes/sample-cost/drafter.metal -o "$out/drafter.air"
xcrun metal -O2 -fno-fast-math -ffp-contract=off -Wall -Wno-unused-variable -I kernels -c ../probes/sample-cost/sample_head.metal -o "$out/sample_head.air"
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift ../probes/sample-cost/Drafter.swift ../probes/sample-cost/SampleCost.swift -o "$out/sample-cost"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift Together.swift main.swift -o "$out/ix-plain"
echo "$out/sample-cost"
