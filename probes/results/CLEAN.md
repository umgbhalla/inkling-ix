# Clean re-measurements (ixprobe harness)

Every number here came through `probes/harness/ixprobe`: idle gate (1-min load < 3, GPU util ≤ 5%), lease, load trace
sampled every 0.5 s, contamination check, per-run scratch dir deleted on exit. Only runs marked clean=1 are used.
Raw outputs, traces and meta: `probes/results/clean/<probe>/run-<k>.{out,trace,meta}`. Machine: Mac16,6, macOS 25F84, on AC.
Mean ± standard error over clean runs. Measured 2026-12-21.

## Settled contradictions

### bf16 in Metal on M4: EXISTS [M]
- Scalar `bfloat` compiles and runs under MSL 3.1, 3.2, 4.0. float→bfloat conversion is round-to-nearest-even (32/32 test values incl. ties; truncation would match only 20/32).
- `simdgroup_bfloat8x8` compiles and runs under MSL 3.1 and 4.0.
- The earlier "no bf16 type" result tested the name `bfloat16`, which is the wrong spelling. Probe: probes/clean/bf16_denorm.swift.
- Still unknown: bf16 simdgroup-matrix throughput vs fp16 (not yet benchmarked).

### fp32 denormals on the GPU: FLUSHED in every math mode [M]
- safe, relaxed and fast all return +0 for: denormal×1, denormal+denormal, normal×normal with a denormal result, fma with a denormal result, denormal×2. The CPU reference keeps them.
- The earlier "fp32 denormals preserved" result is wrong for this setup. cspec must specify flush-to-zero for GPU fp32 (input and output), and the CPU reference (ix-ref C) must emulate it.

## SME2 numerics (GAP-SME-03) [M]
Probe: probes/clean/sme_exact.c, 256 output elements × K=64 accumulation steps, random inputs, 3 clean runs, identical results each run.

| Instruction | Bit-exact scalar model (256/256 match) | Rejected models |
|---|---|---|
| FMOPA fp32 | fused chain: acc = fma(a, b, acc) per step | separate multiply then add (149/256) |
| BFMOPA bf16→fp32 | pair sum a0·b0 + a1·b1 rounded to fp32 **round-to-odd**, then added to acc **round-to-odd** | fma chains (20–26), single RNE rounding (24), RNE pair then RNE add (19), RTO pair then RNE add (26) |
| FMOPA fp16→fp32 (widening) | pair sum rounded once to fp32 (RNE), then RNE add to acc | fma chains (55–61), single rounding of whole sum (146) |

Consequences:
- SME2 fp32 and fp16-widening paths can be exact (C-mode) if cspec defines the reduction order to match.
- The bf16 SME path is round-to-odd, not IEEE RNE. It can still be exact only if cspec models round-to-odd for that op; otherwise use the fp16 or fp32 paths.
- Not tested yet: denormal inputs, NaN/Inf, and FPCR settings in streaming mode.
- Build trap: -march=armv9-a+sme2 makes the compiler emit SVE in normal code and the program dies with SIGILL on M4. Use -mcpu=apple-m4 (probes/clean/BUILD.md).

## GPU bandwidth (bw2, 3 clean of 5) [M]

| Working set | read GB/s | write GB/s | copy GB/s (2×bytes) |
|---|---|---|---|
| 4 MB | 501.9 ± 13.5 | 422.6 ± 0.4 | 832.3 ± 0.6 |
| 16 MB | 744.0 ± 14.1 | 766.8 ± 12.3 | 906.2 ± 3.6 |
| 32 MB | 843.1 ± 1.7 | 850.4 ± 0.9 | 584.0 ± 9.2 |
| 40 MB | 851.5 ± 9.9 | 913.8 ± 18.3 | 513.2 ± 3.7 |
| 48 MB | 794.3 ± 22.6 | 897.0 ± 1.0 | 489.9 ± 0.1 |
| 64 MB | 698.3 ± 1.7 | 915.1 ± 2.7 | 502.3 ± 0.4 |
| 96 MB | 594.0 ± 7.8 | 682.3 ± 3.7 | 481.3 ± 1.0 |
| 256 MB | 553.8 ± 0.9 | 500.0 ± 1.6 | 456.1 ± 0.0 |
| 1 GB | 510.3 ± 0.9 | 418.1 ± 0.3 | 440.0 ± 0.1 |

- DRAM read plateau ≈ 510 GB/s at 1 GB (93% of Apple's 546 GB/s spec). Earlier unclean run: 503–506.
- Cache knee: read stays ≥ 840 GB/s through 40 MB, falls at 48 MB and is clearly gone by 64–96 MB. Clean data puts the SLC effect at roughly 40–64 MB, a bit higher than the earlier 32–48 MB estimate. This is a working-set curve, not a direct size measurement.

## GPU matrix peak (mma, 2 clean of 5) [M]
simdgroup_matrix 8×8: fp16 and fp32 inputs both reach ≈ 15.6 TFLOPS with 8 independent accumulators; with 1 accumulator fp32 gives 14.4 and fp16 only 9.1–9.8. Matches the earlier 14.98 within ~4%.

## GPU latency (lat, 5 clean of 5) [M]

| Metric | Clean value | Earlier (unclean) |
|---|---|---|
| empty dispatch, 1 group × 256 threads (GPU time) | 1.19 ± 0.02 µs | 0.68–0.85 µs |
| dispatch + barrier | 0.79 ± 0.02 µs | 0.68 µs |
| commit → complete (wall) p50 | 98.0 ± 1.4 µs | 72 µs |

The clean commit→complete latency is about 35% higher than the earlier figure. Both were measured on AC; the cause of the difference (GPU power state between runs, background load) is unknown. Use the clean value for the cost model until repeated at another time of day.

## CPU↔GPU shared-event round trip (sync, 3 clean of 5) [M]
p50 = 83, 96, 105 µs across clean runs (mean 95 µs). Earlier: 71 µs. Same caveat as above.

## Exp vs matmul throughput (sfu_tput, 3 clean of 3) [M]
fast::exp, fast::exp2, precise::exp2, half exp, fast divide: 1.94 T op/s each. precise::exp: 1.21 T op/s. fma fp32: 3.97 T op/s. fma fp16: 5.1–7.1 T op/s (noisy).
Matrix units are 15.6 TFLOPS, so exp costs ~1.6% of the MMA time per attention score (H100: ~50%). See spec/14.
The probe's own MMA kernels reported > 100 TFLOPS: the compiler removed work. Untrusted, disabled.

## Harness notes
- First version flagged GPU-busy after our own runs because ioreg's "Device Utilization %" is a lagging average. Fixed: the post-check now waits up to 15 s for it to settle. Runs flagged before the fix are kept but not used.
- One latency run was genuinely contaminated (another process at 1195% CPU) and was discarded.

## Disk and swarm headroom (GAP-INF-02 / INF-03, partial) [M]
- Free on the data volume: 297 GiB. HF cache 145 MB. Repo 8.5 MB.
- Right now 29 agent-like processes (claude, opencode, node, codex) use ≈ 4.5 GB RSS; ≈ 36 GB of memory is free.
- Budget [E]: weights 19.5 GB + repacked copy ≈ 20 GB + capture quota 100 GB + Lean/Mathlib ≈ 5–10 GB + Cargo targets per worktree (shared by mbx) leaves > 150 GB margin.
