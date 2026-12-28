#!/bin/bash
# Build the standalone paired probes in this folder only.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c attn_res_split.metal -o build/attn_res_split.air
xcrun metallib build/attn_res_split.air -o build/attn_res_split.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 attn_res_split_probe.swift -o build/attn_res_split_probe
taskpolicy -b nice -n 19 swiftc -O -j 2 engine_like_probe.swift -o build/engine_like_probe
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c quant_probe.metal -o build/quant_probe.air
xcrun metallib build/quant_probe.air -o build/quant_probe.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 quant_load_probe.swift -o build/quant_load_probe
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c stage_chain.metal -o build/stage_chain.air
xcrun metallib build/stage_chain.air -o build/stage_chain.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 stage_chain_probe.swift -o build/stage_chain_probe
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c grid_barrier_probe.metal -o build/grid_barrier_probe.air
xcrun metallib build/grid_barrier_probe.air -o build/grid_barrier_probe.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 grid_barrier_probe.swift -o build/grid_barrier_probe
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c warm_load.metal -o build/warm_load.air
xcrun metallib build/warm_load.air -o build/warm_load.metallib
xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c expert_read_probe.metal -o build/expert_read_probe.air
xcrun metallib build/expert_read_probe.air -o build/expert_read_probe.metallib
taskpolicy -b nice -n 19 swiftc -O -j 2 expert_read_probe.swift -o build/expert_read_probe
shasum -a 256 build/attn_res_split.metallib build/attn_res_split_probe build/engine_like_probe build/quant_probe.metallib build/quant_load_probe build/stage_chain.metallib build/stage_chain_probe build/grid_barrier_probe.metallib build/grid_barrier_probe build/warm_load.metallib build/expert_read_probe.metallib build/expert_read_probe
