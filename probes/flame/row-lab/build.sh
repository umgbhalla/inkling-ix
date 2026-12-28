#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/row-lab
mkdir -p "$p/build"
tmp=$(mktemp -d "$p/build/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
case "${1:-base}" in
    base) rev=fbe0c22; out="$p/build"; extra=("$p/wide.metal"); flagsSwift=() ;;
    next) rev=062eb47; out="$p/build/next"; extra=("$tmp/share.metal"); flagsSwift=(-D NEXT) ;;
    join) rev=062eb47; out="$p/build/join"; extra=("$tmp/join.metal"); flagsSwift=(-D JOIN) ;;
    lift) rev=4ab6f73; out="$p/build/lift"; extra=("$tmp/lift.metal"); flagsSwift=(-D LIFT) ;;
    *) exit 2 ;;
esac
mkdir -p "$out"
git archive "$rev" engine | tar -x -C "$tmp"
e="$tmp/engine"
python3 -B "$p/prepare.py" "$e" "$tmp" "${1:-base}"
if [[ "$rev" == fbe0c22 ]]; then extra+=("$tmp"/plan_*.metal); fi
for f in "${extra[@]}" "$e"/kernels/*.metal; do
    flags=
    if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then flags=-ffp-contract=off; fi
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math $flags -I "$e/kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/ix.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 1 ${flagsSwift[@]+"${flagsSwift[@]}"} -module-cache-path "$tmp/modules" "$p/main.swift" \
    "$tmp/Engine.swift" "$e"/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/bench"
for f in head_table packed lanes; do
    ln -sfn "../../../../engine/build-instruct/$f" "$p/build/$f"
    if [[ "$out" != "$p/build" ]]; then ln -sfn "../$f" "$out/$f"; fi
    test -e "$out/$f"
done
mv "$tmp/bench" "$tmp/ix.metallib" "$out/"
