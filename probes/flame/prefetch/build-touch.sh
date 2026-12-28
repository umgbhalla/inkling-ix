#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/prefetch
mkdir -p "$p/build/touch"
tmp=$(mktemp -d "$p/build/.touch.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git archive debe7f0 engine probes/flame/cut | tar -x -C "$tmp"
src="$tmp/probes/flame/cut"
# Use the staged Cut host instrumentation before inserting the predicted reads.
sed '/^taskpolicy .*swiftc/,$d' "$src/build.sh" > "$src/prepare.sh"
bash "$src/prepare.sh"
python3 "$p/touch.py" "$src/build/Engine.swift"
for f in "$tmp"/engine/kernels/*.metal "$p/touch.metal"; do
    flags=
    if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then flags=-ffp-contract=off; fi
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math $flags -I "$tmp/engine/kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$src/Cut.swift" "$src/main.swift" "$src/build/Engine.swift" \
    "$tmp"/engine/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/cut"
for f in head_table packed lanes; do
    ln -sfn "../../../../../engine/build-instruct/$f" "$p/build/touch/$f"
    test -e "$p/build/touch/$f"
done
mv "$tmp/cut" "$tmp/ix.metallib" "$p/build/touch/"
python3 - "$p/build/touch" <<'PY'
from pathlib import Path
import sys
tokens = Path("engine/tests/data/prompt.ids").read_text().split()
for n in (26,1168):
    assert len(tokens) >= n
    (Path(sys.argv[1])/f"ids{n}").write_text(" ".join(tokens[:n]) + "\n")
PY
