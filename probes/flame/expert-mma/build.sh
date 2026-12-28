#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/expert-mma
mkdir -p "$p/build"
tmp=$(mktemp -d "$PWD/$p/build/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git archive 2bfe90a engine probes/flame/cut | tar -x -C "$tmp"
cut="$tmp/probes/flame/cut"
e="$tmp/engine"
sed '/^taskpolicy .*swiftc/,$d' "$cut/build.sh" > "$cut/prepare.sh"
bash "$cut/prepare.sh"
python3 -B "$p/prepare.py" "$tmp"
if [[ ${1:-} == prepare ]]; then exit 0; fi
for f in "$tmp/lab.metal" "$e"/kernels/*.metal; do
    if [[ "$f" == */moe.metal ]]; then continue; fi
    flags=
    if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then flags=-ffp-contract=off; fi
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math $flags -I "$e/kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$cut/Cut.swift" "$cut/main.swift" "$cut/build/Engine.swift" \
    "$e"/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/cut"
for f in head_table packed lanes; do
    ln -sfn "../../../../engine/build-instruct/$f" "$p/build/$f"
    test -e "$p/build/$f"
done
for n in 1 4 8; do
    awk -v end="$((57+n))" '{for(i=1; i<=NF && seen<end; i++){print $i; ++seen}} END{if(seen!=end)exit 1}' \
        "$e/tests/data/prompt.ids" > "$p/build/ids$n"
done
mv "$tmp/cut" "$tmp/ix.metallib" "$p/build/"
