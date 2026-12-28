#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/gaps
mkdir -p "$p/build"
tmp=$(mktemp -d "$p/build/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
python3 "$p/instrument.py" "$tmp"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$p/main.swift" \
    "$tmp/Writer.swift" "$tmp/Drafter.swift" engine/{Weights,Profile,Table,Engine,Draft}.swift -o "$tmp/gap"
git rev-parse HEAD > "$tmp/revision"
mv "$tmp/gap" "$tmp/revision" "$p/build/"
