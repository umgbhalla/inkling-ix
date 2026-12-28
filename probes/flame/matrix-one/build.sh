#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
kernels=../../../engine/kernels
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 compose.py "$tmp/attention.metal"
for f in "$tmp/attention.metal" "$kernels/stream.metal" ../../attention-lab/b2.metal; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/matrix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" main.swift -o "$tmp/matrix"
mv "$tmp/matrix" "$tmp/matrix.metallib" build/
