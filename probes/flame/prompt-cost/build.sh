#!/bin/bash
# Run from the engine checkout with the matrix reading switch.
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$p/build"
tmp=$(mktemp -d "$p/build/tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
git rev-parse HEAD > "$tmp/revision"
python3 -B "$p/instrument.py" engine/Engine.swift "$tmp/Engine.swift"
cp engine/build-instruct/ix.metallib "$tmp/"
taskpolicy -b nice -n 19 swiftc -O -j 1 -module-cache-path "$tmp/modules" "$p/main.swift" \
    "$tmp/Engine.swift" engine/{Weights,Table,Draft,Drafter}.swift -o "$tmp/cost"
for f in head_table packed lanes; do
    ln -sfn "../../../../engine/build-instruct/$f" "$p/build/$f"
    test -e "$p/build/$f"
done
mv "$tmp/cost" "$tmp/revision" "$tmp/ix.metallib" "$p/build/"
