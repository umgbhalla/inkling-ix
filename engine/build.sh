#!/bin/bash
# Builds ix and ix.metallib in OUT_DIR (default engine/build). Each model needs its own folder for its tables.
#   engine/build.sh [OUT_DIR]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:-$here/build}"
out="$(cd "${1:-$here/build}" && pwd)"
cd "$here"
for f in kernels/*.metal; do
  # Kernels that add noise must all round a score the same way. The others keep the flags they were tested with.
  exact=()
  if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then exact=(-ffp-contract=off); fi
  xcrun metal -O2 -fno-fast-math ${exact[@]+"${exact[@]}"} -Wall -Wno-unused-variable -c "$f" -o "$out/$(basename "$f" .metal).air"
done
xcrun metallib "$out"/*.air -o "$out/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift Together.swift Writer.swift Chat.swift main.swift -o "$out/ix"
