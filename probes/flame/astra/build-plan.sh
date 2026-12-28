#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 plan.py
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I ../../../engine/kernels -c build/plan.metal -o build/plan.air
taskpolicy -b nice -n 19 xcrun metallib build/plan.air -o "$tmp/plan.metallib"
cp plan-main.swift "$tmp/main.swift"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$tmp/main.swift" -o "$tmp/plan"
mv "$tmp/plan" "$tmp/plan.metallib" build/
