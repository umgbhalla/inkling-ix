#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
mkdir -p build/short
git -C ../../.. archive 98d5535 engine | tar -x -C "$tmp"
mv "$tmp/engine/kernels" "$tmp/kernels"
python3 cut-host.py "$tmp/engine/Engine.swift" "$tmp/Engine.swift"
python3 plan.py
python3 plan-cut.py "$tmp"
for f in "$tmp"/kernels/*.metal build/plan.metal; do
  # Distinguish stock plan_rowpair from this probe's short planner.
  out=$(basename "$f" .metal)
  if [[ "$f" == build/plan.metal ]]; then out=short; fi
  flags=()
  if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then flags=(-ffp-contract=off); fi
  taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math "${flags[@]+"${flags[@]}"}" -I "$tmp/kernels" -c "$f" -o "$tmp/$out.air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" Cut.swift "$tmp/main.swift" "$tmp/Engine.swift" "$tmp"/engine/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/cut"
for f in packed head_table lanes; do
  test -d "../../../engine/build-instruct/$f"
  ln -sfn "../../../../../engine/build-instruct/$f" "build/short/$f"
  test -e "build/short/$f"
done
mv "$tmp/cut" "$tmp/ix.metallib" build/short/
