#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
for name in fold extra; do
    python3 "$name.py"
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I ../../../engine/kernels \
        -c "build/$name.metal" -o "build/air/$name.air"
done
taskpolicy -b nice -n 19 xcrun metallib build/air/*.air -o "$tmp/ix.metallib"
mv "$tmp/ix.metallib" build/ix.metallib
