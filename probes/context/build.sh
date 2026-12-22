#!/bin/bash
# Needs engine/build (ix.metallib). Builds probes/.bin/context.
set -euo pipefail
cd "$(dirname "$0")/../../engine"
mkdir -p ../probes/.bin
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift ../probes/context/main.swift -o ../probes/.bin/context
# Isolated global-attention split probe: attention_all (baseline) + global_split kernels.
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I kernels -c kernels/attention.metal -o ../probes/.bin/attention.air
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -I kernels -c ../probes/context/global_split.metal -o ../probes/.bin/global_split.air
xcrun metallib ../probes/.bin/attention.air ../probes/.bin/global_split.air -o ../probes/.bin/global.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 ../probes/context/global_probe.swift -framework Metal -framework Foundation -o ../probes/.bin/global_probe
