# GPU probes — M4 Max (Mac16,6), macOS 26.5.2 (25F84), Xcode 26.6, Metal 4

All numbers [M] measured on this Mac with the probe sources in `probes/` unless tagged otherwise.
Device: Apple M4 Max, 40 GPU cores, unified memory, `supportsFamily(.apple9/.mac2/.metal3/.metal4)` all true.
Raw probe outputs are reproducible with the listed command.

## GAP-GPU-01 / GAP-GPU-02 — DRAM bandwidth curve and SLC knee

Probes: `probes/bw.swift` (large sizes, 64 KB–16 GB) and `probes/bw2.swift` (occupancy-correct grid,
256 KB–1 GB, for the cache knee). Method: grid-stride kernels, shared MTLBuffers, 5 runs median of GPU
end−start time, repeated kernels per command buffer. `copy` counts bytes read+written (2×size).

Large-size curve (`bw`, 2048×256 threads):

| Size | read GB/s | write GB/s | copy GB/s (2×bytes) |
|---|---:|---:|---:|
| 4 MB | 243.7 | 236.3 | 472.4 |
| 16 MB | 724.9 | 729.1 | 894.7 |
| 48 MB | 635.7 | 744.2 | 487.6 |
| 64 MB | 613.3 | 875.5 | 481.4 |
| 128 MB | 541.2 | 572.3 | 463.1 |
| 256 MB | 524.9 | 473.1 | 449.9 |
| 512 MB | 512.8 | 429.7 | 441.6 |
| 1 GB | 503.3 | 409.4 | 439.7 |
| 2 GB | 502.6 | 405.6 | 437.9 |
| 4 GB | 497.6 | 393.4 | 435.7 |
| 8 GB | 494.9 | 285.2 | 427.1 |
| 12 GB | 493.1 | 248.3 | — |
| 16 GB | 474.6 | 230.3 | — |

Refined cache-knee sweep (`bw2`, groups = min(2048, ceil(n4/256)), 256 threads/group):

| Size | read GB/s | write GB/s | copy GB/s (2×bytes) |
|---|---:|---:|---:|
| 1 MB | 272.8 | 265.0 | 453.6 |
| 4 MB | 535.6 | 437.8 | 858.4 |
| 8 MB | 488.5 | 470.9 | 781.7 |
| 12 MB | 637.6 | 612.9 | 893.7 |
| 16 MB | 736.3 | 739.0 | 901.7 |
| 20 MB | 784.6 | 838.6 | 904.1 |
| 24 MB | 813.1 | 838.5 | 699.2 |
| 32 MB | 827.1 | 859.7 | 524.7 |
| 40 MB | 750.8 | 884.2 | 494.2 |
| 48 MB | 601.2 | 760.8 | 485.7 |
| 64 MB | 571.8 | 822.5 | 475.3 |
| 96 MB | 539.6 | 584.7 | 475.6 |
| 128 MB | 523.1 | 549.5 | 462.4 |
| 256 MB | 523.4 | 467.8 | 449.6 |
| 512 MB | 511.8 | 430.6 | 441.3 |
| 1 GB | 505.7 | 409.9 | 438.6 |

Findings:
- Sustained large-buffer DRAM read ≈ **475–523 GB/s**, copy ≈ **436–440 GB/s** (2×bytes/time; effective
  one-way ≈ 220 GB/s per direction), write ≈ **393–410 GB/s** up to 4 GB and falls to 230–285 GB/s at 8–16 GB
  (memory-pressure / compressible-page effects; do not use the >4 GB write rows as a DRAM ceiling).
- SLC knee: read peaks **827 GB/s at 32 MB**, 751 at 40 MB, drops to **601 GB/s at 48 MB** and 572 at 64 MB;
  copy peaks **904 GB/s at 20 MB**, 699 at 24 MB, **525 at 32 MB**, 494 at 40 MB. The drop is consistent with
  an SLC capacity of roughly **32–48 MB** (copy sees the 2× footprint so its knee is earlier). [M, method:
  repeated-kernel working-set curve]
- Apple spec 546 GB/s [S]; measured sustained read is ~87–96% of spec at ≥256 MB.

Status: GPU-01 **closed** (curve; repeatability of the large-size plateau within ~3%: 497.6/503.3/502.6/494.9/
474.6 GB/s for 1/2/4/8/16 GB). GPU-02 **closed** (SLC capacity estimate ~32–48 MB with method [M]; exact
die-level size still not read from a primary source).

## GAP-GPU-03 — fp16 vs bf16 simdgroup-matrix peak

Probe: `swiftc -O -framework Metal -framework Foundation probes/mma.swift -o probes/mma && ./probes/mma`
plus `probes/mma_sweep.swift`, `probes/mma_check.swift`.

- **bf16 in MSL (CORRECTED 2026-12-22)**: the MSL scalar type is **`bfloat`**, not `bfloat16`.
  `__HAVE_BFLOAT__` is defined under `-std=metal4.0`; `bfloat`, `bfloat2/3/4`, `simdgroup_bfloat8x8`,
  mixed `simdgroup_matrix<float,8,8>` with bfloat inputs, and MPP bfloat matmul all compile and run on
  this M4 Max (runtime: simdgroup 12.95 TFLOPS with exact test output 16390; MPP bf16 15.16 TFLOPS at
  4096^3 vs fp16 15.24). `bfloat16` is a reserved name/wide-vector typedef and fails. See
  probes/results/METAL-UNDOC.md, METAL-STATIC.md. [M]
- **half `simdgroup_matrix<half,8,8>`**: peak **14.98 TFLOPS** (131072 threads, 128 threads/group, 4/8/16
  independent accumulators; 1024 iterations of `simdgroup_multiply_accumulate` per kernel; 3 runs median).
  With loaded A/B operands: 14.50–14.98 TFLOPS. [M]
- **float `simdgroup_matrix<float,8,8>`**: peak **14.98 TFLOPS** (same harness); 8×8×8 GEMM vs fp64 CPU
  reference max abs error **6.2e-6** (fp32 accumulation, not half-emulated). [M]
- Conclusion: on M4 Max the measured simdgroup matrix peak is ~**15 TFLOPS for both fp16 and fp32** (no
  bf16 path); this is about the same as the 40-core GPU's fp32 ALU peak (Apple marketing ~16.8 TFLOPS [S]),
  so no extra fp16-over-fp32 peak was observed with this 8×8×8 harness. [M]

Status: GPU-03 **closed** (bf16 native = no; fp16/fp32 peaks measured). Note: M5 neural accelerators absent.

## GAP-GPU-04 — Metal 4 tensor API / Metal Performance Primitives (MPP) on M4

Probes: `probes/mpp_gemm.metal`, `probes/mpp_run.swift`, `probes/mpp_bench.swift`,
`probes/tensor_test.swift`; headers under `$(xcrun --show-sdk-path)/System/Library/Frameworks/Metal*.framework`.

- Host API present on M4: `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4ComputeCommandEncoder`,
  `MTL4Compiler`, `MTL4MachineLearningCommandEncoder` (`dispatchNetworkWithIntermediatesHeap:`), `MTLTensor`,
  `MTLResidencySet`, `MTLBuffer.newTensorWithDescriptor:offset:error:`. `MTLDevice.newTensorWithDescriptor`
  and `MTL4ArgumentTable.setResource(_:bufferIndex:)` work. MTL4 requires a residency set containing buffers and
  tensors (`useResidencySet`) or the shader reads zeros / writes are lost. [M]
- `MetalPerformancePrimitives` ships `MPPTensorOpsMatMul2d.h` (`mpp::tensor_ops::matmul2d_descriptor`,
  `matmul2d<desc, execution_simdgroups<4>>`) and `MPPTensorOpsConvolution2d.h`; it compiles offline with
  `xcrun metal -std=metal4.0` for M4 and runs through the MTL4 tensor/argument-table path. [M]
- MPP `matmul2d` half×half→fp32 benchmark (`probes/mpp_bench.swift`): 256³ 2.21; 512³ 7.12; 1024³ **13.93**;
  2048³ 10.24; 4096³ **12.70**; 4096×2048×2048 9.53; M=1,N=1152,K=2304 4.23 TFLOPS. [M]
- Decision: on M4 (no M5 neural accelerators) MPP matmul peaks at ~**13.9 TFLOPS**, comparable to hand
  `simdgroup_matrix` (~15.0 TFLOPS); it does not unlock a faster matrix unit on M4. Its value is ergonomic
  tiled matmul + tensor handles, not extra throughput. Hand kernels remain the reference for exactness and
  bitwise control; MPP may be useful for baselines or non-critical paths. [M]+[S]

Status: GPU-04 **closed** for the decision table (numbers + API availability).

## GAP-GPU-05 — dispatch / barrier / commit latency

Probe: `swiftc -O -framework Metal -framework Foundation probes/lat.swift -o probes/lat && ./probes/lat`
and `probes/sync.swift`.

| Measurement | Result |
|---|---:|
| empty kernel dispatch inside one command buffer, 1 group × 32 threads | GPU 0.72 µs, wall 0.92 µs |
| same, 1 group × 256 threads | GPU 0.68 µs, wall 0.90 µs |
| same, 64 groups × 256 threads | GPU 0.85 µs, wall 1.06 µs |
| same, 2048 groups × 256 threads | GPU 12.83 µs, wall 13.05 µs |
| dispatch + `memoryBarrier(.buffers)` between dispatches (1 group × 32) | 0.68 µs per dispatch+barrier |
| single empty command buffer commit→complete (wall, 2000 samples) | p50 **72.0 µs**, p90 100.0 µs, p99 123.0 µs |
| CPU→GPU→CPU MTLSharedEvent ping-pong round trip (500 samples) | p50 **70.9 µs**, p90 96.9 µs, p99 130.1 µs |

Implications: in-command-buffer dispatch+barrier is sub-µs, but a separate command-buffer commit/wait or
event round trip costs ~70 µs at p50 (not the ~5 µs assumed in the plan [E]). Chaining work in one command
buffer is ~100× cheaper than per-layer CPU sync. [M]

Status: GPU-05 **closed**.

## GAP-GPU-06 — macOS GPU watchdog limit

Probe: `swiftc -O -framework Metal -framework Foundation probes/watchdog.swift -o probes/watchdog`,
a single busy FMA-loop compute kernel with growing target duration, one command buffer, `waitUntilCompleted`.

- Display asleep (`system_profiler` reports Display Asleep: Yes): 1, 2, 4, 8, 20, 40, 60, 120 s target runs all
  completed with `cb.error = nil`, exit 0; measured actual durations 0.9, 1.2, 2.2, 4.3, 8.4, 14.5, 23.6, 34.5,
  **63.6 s**. No kill, no timeout error. [M]
- Display on (`caffeinate -u -t 5` woke the display; `system_profiler` Online: Yes): 30 s target run completed
  in 18.0 s, `err=nil`, exit 0. [M]
- So no watchdog kill was observed for a single compute command buffer up to **≥63.6 s display off** and
  **≥18 s display on**. The plan's worry about a short (~seconds) kill was not reproduced for compute kernels;
  long prefills should still be chunked for responsiveness/error recovery, and the true kill threshold (if any)
  above these durations is not yet found.

Status: GPU-06 **closed** as a lower bound (≥63.6 s off, ≥18 s on); exact maximum not reached.

## GAP-GPU-07 — Metal float behaviour on M4

Probes: `probes/float.swift`, `probes/float2.swift`, `probes/float3.swift`.

- **Denormals (fp32) are preserved** (no FTZ in these ops): 1e-40 input bits `0x000116c2`, ×1.0 preserved,
  1e-40+1e-40 = 1.99999e-40 (`0x00022d84`), 1e-38/2 = 5e-39, comparison sees it as non-zero. [M]
- **FMA contraction is on even with `mathMode = .safe`**: `a*b+c` matched CPU `fma` bits in **1024/1024**
  crafted cases for safe, relaxed and fast modes; explicit `fma()` matched CPU fma 1024/1024. Do not expect
  separate mul+add unless you force it (e.g. prevent contraction). [M]
- `MTLCompileOptions.mathMode` safe/relaxed/fast produced **identical** results in our unary tests and FMA
  contraction; no observable difference in this harness. [M]
- **Unary precision** (1024 inputs × {0.001,0.1,0.5,1,2,3.14159,10,100,1000} scaled; vs Double→Float
  correctly-rounded reference, ULP diff of bit patterns):
  - `exp`: max 6 ULP, mean 0.70 ULP
  - `rsqrt`: max 1 ULP, mean 0.05 ULP
  - `log`: max 3 ULP, mean 0.49 ULP
  - `sin` (range ≤ ~1000): max 2 ULP, mean 0.44 ULP; for huge arguments (1e30) argument reduction differs
    massively from libm (expected).
  - `tanh`: max **403 ULP**, mean 22.38 ULP on the same range; and **tiny inputs return 0**: `tanh(1e-38)`,
    `tanh(1e-30)`, `tanh(1e-20)`, `tanh(1e-10)` all gave bits `0x00000000`; `tanh(1e-5)` works
    (`0x3727ff92`). Behaviour is consistent with `(exp(2x)−1)/(exp(2x)+1)` losing small x when exp(2x)
    rounds to 1. `pow(x,0.5)` on tiny x gives non-zero (`1e-10 → 0x26901d7d`). [M]
- `simd_sum` over a crafted vector gave identical bits in all lanes (`0x4d3ebc23` = 200000048.0), deterministic
  across lanes; exact reduction order not yet proven. [M]

Status: GPU-07 **closed** for denormals/FMA/mathMode/unary ULP/tiny tanh; reduction order of `simd_sum` still
open detail.

## GAP-GPU-08 — simdgroup-matrix determinism and row independence

Probe: `probes/mma_check.swift` (float `simdgroup_matrix<float,8,8>` 8×8×8 GEMM).

- Varying rows 1–7 of A over 20 random trials while keeping row 0 fixed: output row 0 bit pattern was
  identical every time (`row_independent=true`); repeating the same computation gave identical bits
  (`deterministic=true`). [M]
- Half path not yet tested for row independence; mark partial if the theorem needs fp16 too.

Status: GPU-08 **partial** (float yes; half to confirm).

## GAP-GPU-09 — device limits and occupancy properties

Probe: `probes/device.swift`, `probes/limits.swift` (`./probes/device`, `./probes/limits`).

| Property | Value |
|---|---|
| name / registryID | Apple M4 Max / 4294968426 |
| hasUnifiedMemory | true |
| recommendedMaxWorkingSetSize | 55,662,788,608 B (51.84 GiB) |
| currentAllocatedSize (idle) | 81,920 B |
| maxBufferLength | 41,747,087,360 B (38.88 GiB) |
| maxThreadgroupMemoryLength | 32,768 B (32 KiB) |
| maxTotalThreadsPerThreadgroup (pipeline) | 1024 |
| threadExecutionWidth | 32 |
| maxThreadsPerThreadgroup (MTLSize) | 1024 × 1024 × 1024 |
| staticThreadgroupMemoryLength | 0 |
| supportsFamily apple7/apple8/apple9/mac2/metal3/metal4 | true / true / true / true / true / true |
| argumentBuffersSupport | 1 (tier 2) |
| readWriteTextureSupport | 2 |
| maxArgumentBufferSamplerCount | 500000 |
| supportsDynamicLibraries / FunctionPointers / QueryTextureLOD | true / true / true |
| supports32BitFloatFiltering / 32BitMSAA / BCTextureCompression | true / true / true |
| counterSets | ["timestamp"] → ["GPUTimestamp"] only |
| location / headless / removable / lowPower | 0 / false / false / false |

Status: GPU-09 **closed** (table [M]; Apple feature-set tables can be cross-referenced in spec).

## GAP-GPU-12 — GPU-wired memory cap at default `iogpu.wired_limit_mb=0`

Probes: `probes/wired.swift`, `probes/wired2.swift`, `probes/wired3.swift`; sysctls.

- Defaults: `iogpu.wired_limit_mb = 0`, `iogpu.wired_limit = 0`, `debug.iogpu.wired_limit_mb = 0`,
  `debug.iogpu.wired_limit = 0`, `iogpu.dynamic_lwm = 1`, `iogpu.wired_lwm_mb = 0`; `hw.memsize = 68,719,476,736`
  (64 GiB). [M]
- `MTLDevice.recommendedMaxWorkingSetSize = 55,662,788,608 B` = **51.84 GiB** = 0.81 × 64 GiB (not 75%). [M]
- Lazy allocation: 1 GiB `MTLBuffer`s reached **60 GiB** (capped by probe) with no failure;
  `currentAllocatedSize` 64,424,591,360 B. Pages were not resident/wired yet. [M]
- GPU-touched allocation (`probes/wired3.swift`: each 1 GiB buffer touched one uint per 16 KiB page by a
  compute kernel, sequentially, all buffers kept alive): reached **56 GiB** with no `makeBuffer` or
  command-buffer error, but memory pressure was severe (free pages fell to ~4k; wired pages fell as the
  system compressed/evicted; swap used ~2.2 GB). This shows the default is not a hard 48/51.84 GiB allocation
  refusal for sequential touches; residency was not kept simultaneous. [M]
- Open: true simultaneous GPU-wired residency cap (all pages resident at once) not isolated; mark partial.

Status: GPU-12 **partial** (recommended/limits exact [M]; hard failure threshold not reached under safe probe).

## GAP-GPU-10 (P3) — G16 machine code

Not probed beyond compiling AIR (`probes/mm.s` shows `air.simdgroup_matrix_8x8_multiply_accumulate...`);
no G16 disassembler (dougallj/applegpu supports G13 per plan [search-summary]). Status: **open/partial**.
