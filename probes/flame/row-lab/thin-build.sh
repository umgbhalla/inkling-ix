#!/bin/bash
# CPU build only. Cut instruments an archived engine, never the active build.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/row-lab
out=$PWD/$p/build/thin
mkdir -p "$out"
tmp=$(mktemp -d "$out/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git archive f68bfb0 engine probes/flame/cut | tar -x -C "$tmp"
python3 -B "$p/thin.py" "$tmp"
k="$tmp/engine/kernels"
for f in "$k"/*.metal "$tmp/lift.metal"; do
    flags=
    if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then flags=-ffp-contract=off; fi
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math $flags -I "$k" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/ix.metallib"
CUT_OUT="$tmp/host" bash "$tmp/probes/flame/cut/build.sh"
for f in head_table packed lanes; do
    ln -sfn "../../../../../engine/build-instruct/$f" "$out/$f"
    test -e "$out/$f"
done
for width in 4 8; do
    tr -s ' \n' '\n\n' <engine/tests/data/prompt.ids | sed -n "1,$((1160 + width))p" >"$out/ids$width"
    test "$(wc -w <"$out/ids$width")" -eq $((1160 + width))
done
mv "$tmp/host/cut" "$tmp/ix.metallib" "$out/"
shasum -a 256 "$out"/{cut,ix.metallib}
