#!/bin/bash
# CPU-only build of the wide-expert ordering probe (no new kernels; uses main kernels).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
out="${1:-$root/probes/.bin/wide-expert}"; mkdir -p "$out"
cd "$root/engine"
for f in kernels/*.metal ../probes/wide-expert/breakdown.metal; do
  xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I kernels -c "$f" -o "$out/$(basename "$f" .metal).air"
done
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift ../probes/wide-expert/Bench.swift -o "$out/wide-probe"
echo "$out/wide-probe"
