#!/bin/bash
# Build the observer in a private folder with the same library and Instruct tables as the tested engine.
set -euo pipefail
: "${IX_SCRATCH:?call through probes/harness/ixprobe}"
version=07ed3fcfa97ed367023633d3519e88b049d21a32
probe="$(cd "$(dirname "$0")" && pwd)"
out="$(cd "$1" && pwd)"
test -f "$out/ix.metallib"
test ! -e "$out/observe"
src="$IX_SCRATCH/src"
mkdir "$src"
for unit in Weights Profile Table Engine Draft Drafter Writer; do
    git -C "$probe" show "$version:engine/$unit.swift" > "$src/$unit.swift"
done
# Swift file-private state stays private. Append only observers, to scratch copies.
cat "$probe/Target.swift" >> "$src/Engine.swift"
cat "$probe/Draft.swift" >> "$src/Drafter.swift"
cp "$probe/main.swift" "$src/"
cd "$src"
shasum -a 256 *.swift
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift Writer.swift main.swift -o "$out/observe"
shasum -a 256 "$out/observe"
