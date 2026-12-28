#!/bin/bash
# Builds build/cut from the engine sources, with every dispatch and barrier going through Cut.
set -euo pipefail
cd "$(dirname "$0")"; e=../../../engine; mkdir -p build
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
python3 cut-host.py "$e/Engine.swift" build/Engine.swift
python3 variants.py build/Engine.swift
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" Cut.swift main.swift build/Engine.swift $e/{Weights,Profile,Table,Draft,Drafter}.swift -o "$tmp/cut"
mv "$tmp/cut" build/cut
