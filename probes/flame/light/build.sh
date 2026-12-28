#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
engine=../../../engine
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 prepare.py "$engine" "$tmp"
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$engine/kernels" -c "$tmp/light.metal" -o "$tmp/light.air"
taskpolicy -b nice -n 19 xcrun metallib "$tmp/light.air" -o "$tmp/light.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$engine"/{Weights,Profile,Table,Draft,Drafter}.swift "$tmp/Engine.swift" main.swift -o "$tmp/light"
mv "$tmp/light" "$tmp/light.metallib" build/
