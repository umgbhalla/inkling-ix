#!/bin/bash
# The test of divide() in engine/kernels/common.h: bash probes/fold/build.sh, then probes/harness/ixprobe NAME --lease gpu -- probes/fold/build/divide probes/fold/build/divide.metallib
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p build
xcrun metal -O2 -fno-fast-math divide.metal -o build/divide.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 divide.swift -o build/divide
