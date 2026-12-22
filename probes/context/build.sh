#!/bin/bash
# Needs engine/build (ix.metallib). Builds probes/.bin/context.
set -euo pipefail
cd "$(dirname "$0")/../../engine"
mkdir -p ../probes/.bin
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift ../probes/context/main.swift -o ../probes/.bin/context
