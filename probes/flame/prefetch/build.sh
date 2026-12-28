#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/prefetch
mkdir -p "$p/build"
tmp=$(mktemp -d "$p/build/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cp engine/Engine.swift "$tmp/Engine.swift"
cat >> "$tmp/Engine.swift" <<'SWIFT'

extension Engine {
    var observedStride: Int { arena.size }
    var observedBuffer: MTLCommandBuffer { cb }
}
SWIFT
taskpolicy -b nice -n 19 swiftc -O -j 1 -module-cache-path "$tmp/modules" "$p/main.swift" "$tmp/Engine.swift" \
    engine/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/observe"
mv "$tmp/observe" "$p/build/"
