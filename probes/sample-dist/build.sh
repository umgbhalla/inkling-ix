#!/bin/bash
# CPU-only build of the distribution-test harness from the current joined branch's engine sources.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
out="${1:-$root/probes/.bin/sample-dist}"; mkdir -p "$out"
cd "$root/engine"
for f in kernels/*.metal; do
  if rg -q '#include "gumbel.h"' "$f"; then
    xcrun metal -O2 -fno-fast-math -ffp-contract=off -Wall -Wno-unused-variable -c "$f" -o "$out/$(basename "$f" .metal).air"
  else
    xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c "$f" -o "$out/$(basename "$f" .metal).air"
  fi
done
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift ../probes/sample-dist/DistTest.swift -o "$out/dist-test"
echo "$out/dist-test"
