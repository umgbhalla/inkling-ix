#!/bin/bash
# Builds the Metal 4 timing probe into build/.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p build
xcrun metal -O2 -c chain.metal -o build/chain.air && xcrun metallib build/chain.air -o build/chain.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 main.swift -o build/chain
