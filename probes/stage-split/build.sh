#!/bin/bash
# CPU-only build of the stage-split probe from the current worktree's engine sources.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
out="${1:-$root/probes/.bin/stage-split}"; mkdir -p "$out"
cd "$root/engine"
for f in kernels/*.metal; do
  xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I kernels -c "$f" -o "$out/$(basename "$f" .metal).air"
done
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift ../probes/stage-split/StageSplit.swift -o "$out/ix"
echo "$out/ix"
