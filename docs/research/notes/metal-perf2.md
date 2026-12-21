# Metal PERF2 notes — deeper undocumented performance research (M4 Max)

Date: 2026-12-22. Full detail: `probes/results/METAL-PERF2.md`, `METAL-PERF2-STATIC.md`,
`METAL-PERF2-WEB.md`; src `probes/metal-undoc/` (`GOAL-PERF2.md`, `mpp_fusion*`, `math_tax.swift`,
`mmap_probe.swift`, `ring_probe.swift`, `bf16_num_probe.swift`, `int4_probe.swift`).
All runtime probes via `probes/harness/ixprobe` GPU lease; no kernel panic.

## Clear measured gains [M]
- **MPP cooperative-tensor epilogue fusion:** fused matmul+epilogue is bit-exact (maxDiff=0) and avoids
  the C-matrix round trip: (plain+epilogue)/fused = 1.059× (4096³), 1.112× (2048³), 1.170× (1024³),
  1.145× (2304×1152×2304), 1.115× (512×3072×2304), 1.152× (128×3072×2304). Fused ≈ plain cost.
- **Metal 4 pipelined ring:** 8-dispatch sync p50 82.0 µs/step vs ring-of-4 28.4 µs/step = **2.89×**
  host throughput (on top of PERF1 sync MTL4 2.00× vs classic).
- **Exact-mode op tax:** fast→precise cost exp 1.29×, tanh 3.28×, rsqrt 2.29×, log 1.73×, sigmoid 1.23×;
  `metal::precise::tanh` per-op equals global precise cost and cuts max ULP 24→2 on tested grid.
- **bytesNoCopy mmap weights:** avoids 11.51 ms/128 MB copy (11.66 GB/s) with equal warm read bandwidth
  (451.4 vs 445.7 GB/s) and near cold pass (0.71 vs 0.57 ms); prefault required.
- **MPP bf16 accumulates fp32:** crafted 2048+255×1 gives 2303.0 exact; native bf16 is usable (L4).
- **MPP int4b verified:** `MTLTensorDataType.int4` works (macOS 26.4+), 128 B padded strides; crafted
  signed low-nibble test returned 16.0 (8×-1+24×+1) → low-nibble-first signed int4 confirmed.
- **Verification:** no kernel panic/GPU reset; ixprobe clean/metadata stored under
  `probes/results/clean/METAL-perf2-*`.
