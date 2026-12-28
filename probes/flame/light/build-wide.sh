#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
engine=../../../engine
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 wide.py "$engine" "$tmp"
cp wide-main.swift "$tmp/main.swift"
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$engine/kernels" -c "$tmp/wide.metal" -o "$tmp/wide.air"
taskpolicy -b nice -n 19 xcrun metallib "$tmp/wide.air" -o "$tmp/wide.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$engine"/{Weights,Profile,Table,Draft,Drafter}.swift "$tmp/Engine.swift" "$tmp/main.swift" -o "$tmp/wide"
mv "$tmp/wide" "$tmp/wide.metallib" build/
