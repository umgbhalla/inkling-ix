# CPU / SME2 probes — M4 Max (Mac16,6), macOS 26.5.2 (25F84)

All numbers [M] measured on this Mac. Sources: `probes/sme_bench2.c`, `probes/sme_sync.c`, `probes/sme_iso.c`,
`probes/sme_test.c`; compiler Xcode clang 21 (`Apple clang version 21.0.0`), `-O2 -march=armv9-a+sme2`.

## CPU features (sysctl)

- 12 P cores + 4 E cores (`hw.ncpu=16`, perflevel0=12, perflevel1=4), 16 KiB pages, 128 B lines, P L1d 128 KiB,
  P L2 16 MiB per 6 cores, E L2 4 MiB. [M]
- `hw.optional.arm.FEAT_SME=1`, `FEAT_SME2=1`, `SME2p1=0`; `SME_F32F32=1`, `SME_BI32I32=1`, `SME_B16F32=1`,
  `SME_F16F32=1`, `SME_I8I32=1`, `SME_I16I32=1`, `FEAT_SME_F64F64=1`, `FEAT_SME_I16I64=1`,
  `FEAT_SME_F16F16=0`, `FEAT_SME_B16B16=0`; `hw.optional.arm.sme_max_svl_b=64` (SVL = 64 bytes = 512 bits). [M]
- Toolchain: `-march=armv9-a+sme2` and `<arm_sme.h>` compile; clang's generated `__arm_streaming` /
  `__arm_new("za")` function test crashed with SIGILL in our harness, while direct inline asm
  (`smstart sm; smstart za; fmopa ...; smstop za; smstop sm`) works reliably; benchmarks use inline asm.

## GAP-SME-01 — SME2 throughput per dtype × threads

Method: 4 independent ZA tiles (za0..za3) in a loop of `fmopa zaN.s` / `bfmopa zaN.s` / `smopa zaN.s`,
per-thread 4-tile loop of 25M iterations, median of short runs; operations counted as:
FMOPA.S = 2·16·16 = 512 FLOPs, FMOPA/ BFMOPA .H→.S = 2·32·32 = 2048 FLOPs, SMOPA .B→.S = 2·64·64 = 8192 OPS
(standard SME semantics for SVL=64 B). Threads via pthreads, not pinned.

| threads | f32 TFLOPS | f16→f32 TFLOPS | bf16→f32 TFLOPS | int8→int32 TOPS |
|---:|---:|---:|---:|---:|
| 1 | 1.95 | 3.96 | 3.98 | 15.90 |
| 2 | 3.58 | 7.32 | 7.68 | 28.37 |
| 4 | 3.79 | 8.13 | 8.09 | 31.98 |
| 6 | 4.03 | 8.19 | 8.24 | 32.68 |
| 8 | 4.19 | 8.30 | 8.43 | 33.62 |
| 12 | 4.05 | 8.21 | 8.10 | 33.54 |

- One independent tile is latency-bound (f32 ~0.31–0.45 TFLOPS, f16 ~0.63–0.97, s8 ~6.7–7.2 per thread);
  4 tiles hide the latency and give the per-thread peak above. [M]
- Chip-wide measured peak: **~4.1 TFLOPS f32, ~8.3 TFLOPS f16, ~8.4 TFLOPS bf16, ~33.5 TOPS int8**.
- Scaling saturates at ~2× a single thread even with 12 threads → consistent with **two SME units, one per
  6-core P cluster**, shared by the cores of that cluster (2 threads are placed on both clusters; 4–12 threads
  do not exceed 2×). Caveat: threads were not pinned; per-cluster placement inferred from scaling, not from
  topology counters. [M]

Status: SME-01 **closed** (table per dtype × threads; 2-unit inference).

## GAP-SME-02 — SME unit count and streaming-mode entry/exit cost

Probe: `probes/sme_sync.c` (10M iterations each, `clock_gettime`):

| Sequence | Avg cost |
|---|---:|
| `smstart sm; smstop sm` | **11.51 ns** |
| `smstart za; smstop za` | **7.40 ns** |
| `smstart sm; smstart za; zero {za}; smstop za; smstop sm` | **16.33 ns** |

- Unit count inference: throughput per unit is ~2.0 TFLOPS f32 / ~4.0 TFLOPS f16/bf16 / ~16 TOPS int8;
  chip total saturates at ~2× that across up to 12 threads → **2 SME units** (one per P cluster). [M]
- Streaming entry/exit is ~10–16 ns, so short ops are not dominated by mode switching; the dominant cost is
  the dependency latency of a single ZA tile (use ≥4 tiles for throughput). [M]

Status: SME-02 **closed**.

## GAP-SME-03 — Can SME2 reproduce cspec rounding exactly?

Not tested yet (needs ix-ref cspec ops and bitwise vectors). Observations relevant to it: FMOPA/ BF MOPA
accumulate in fp32 into ZA; bf16 inputs are native (B16F32=1); fp16→fp16 is not available (F16F16=0), but
fp16→fp32 is. Status: **open** (blocked on T-REF/cspec).

## GAP-CPU-04 — plain-CPU fp64 / C-mode reference speed

Not measured (T-REF has not landed). A scalar 12-thread memory-read loop reached ~59.6 GB/s on a 512 MB
buffer (`probes/coexec_cpu.swift`), which is only a memory-load datapoint, not the reference model speed.
Status: **open**.
