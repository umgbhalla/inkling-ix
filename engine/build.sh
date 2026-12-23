#!/bin/bash
# Builds ix and ix.metallib in OUT_DIR (default engine/build). Each model needs its own folder for its tables.
#   engine/build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:-$here/build}"
out="$(cd "${1:-$here/build}" && pwd)"
cd "$here"
for f in kernels/*.metal; do
  flags=()
  case "$(basename "$f")" in
    sample_final.metal|drafter_final.metal) flags+=(-ffp-contract=off);;
  esac
  xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable "${flags[@]}" -c "$f" -o "$out/$(basename "$f" .metal).air"
done
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift Together.swift Writer.swift Chat.swift main.swift -o "$out/ix"
