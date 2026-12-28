#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
kernels=../../../../engine/kernels
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
# Reuse the head fragment arrangement. Unlike logits these results round to BF16.
python3 - "$tmp/step.metal" <<'PY'
import sys
from pathlib import Path
s=Path('../../../weights/head-window/step.metal').read_text()
assert s.count('    uint dst = row + p * 8;')==1
s=s.replace('    uint dst = row + p * 8;', '    result = float2(bf(result.x), bf(result.y));\n    uint dst = row + p * 8;')
Path(sys.argv[1]).write_text(s)
PY
for f in "$kernels/dense.metal" "$tmp/step.metal"; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -Wall -I "$kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp/dense.air" "$tmp/step.air" -o "$tmp/lanes.metallib"
taskpolicy -b nice -n 19 xcrun clang++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -fobjc-arc \
    -framework Foundation -framework Metal main.mm -o "$tmp/lanes"
mv "$tmp/lanes" "$tmp/lanes.metallib" .
