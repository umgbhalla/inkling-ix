#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/agreement
mkdir -p "$p/build"
tmp=$(mktemp -d "$p/build/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
taskpolicy -b nice -n 19 swiftc -O -j 1 -module-cache-path "$tmp/modules" "$p/main.swift" \
    engine/{Weights,Profile,Table,Engine,Draft,Drafter}.swift -o "$tmp/agreement"
git rev-parse HEAD > "$tmp/revision"
mv "$tmp/agreement" "$tmp/revision" "$p/build/"
cp engine/build-instruct/ix.metallib "$p/build/ix.metallib"
for f in packed head_table lanes; do
    ln -sfn "../../../../engine/build-instruct/$f" "$p/build/$f"
    test -e "$p/build/$f"
done
