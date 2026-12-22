#!/bin/bash
# Builds engine/build/ix and ix.metallib.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
for f in kernels/*.metal; do
  xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c "$f" -o "build/$(basename "$f" .metal).air"
done
xcrun metallib build/*.air -o build/ix.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift Together.swift main.swift -o build/ix
