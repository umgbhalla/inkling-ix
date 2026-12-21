# Metal undocumented / untested features — M4 Max probe notes

Date: 2026-12-22. Detailed results and raw numbers: `probes/results/METAL-UNDOC.md` (+
`METAL-STATIC.md` 90 compile-only probes, `METAL-WEB.md` sources). Packet card:
`packets/R-METAL-UNDOC.md`. All runtime probes ran via `probes/harness/ixprobe` under the GPU lease;
no kernel panic or GPU reset.

## Clear measured gains [M]
- **Exactness controls:** `MTLCompileOptions.mathFloatingPointFunctions = .precise` cuts tanh max error
  403→1 ULP, exp 6→1, rsqrt 1→0 and fixes tiny tanh (fast returns 0 for x≤1e-8; precise accurate to
  1e-38). `#pragma clang fp contract(off)` disables FMA contraction (separate fmul+fadd matches 1024/1024
  bits). Cost: precise tanh 2.83× slower, exp 1.42× slower.
- **Metal 4 submission stack:** classic empty commit p50 100.0 µs → MTL4 64.0 µs; 8-dispatch sync step
  p50 142.1 → 71.0 µs (2.00×).
- **`MTLBinaryArchive`:** 16 heavy kernels cold pipeline creation 134.67 ms → archived load+create
  0.83 ms (~162×; archive 541,616 B).
- **`MTLIOCommandQueue` batched loads:** 128 MB 8.15 GB/s (POSIX read+copy) → 79.37 GB/s (9.74×).
- **Native `bfloat`:** MSL type is `bfloat` (not `bfloat16`). Runtime: simdgroup bfloat→f32 12.95 TFLOPS
  (half 15.61), MPP bf16 15.16 TFLOPS at 4096³ ≈ fp16 15.24. Corrects earlier GPU-03 "bf16 emulated" note.
- **Blit/compute overlap:** 1.098× (82.5 vs 90.6 ms) across two queues.

## No clear gain [M]
- MPP `relaxed_precision=true` vs false (interleaved AB): within noise (4096³ 15.18 vs 15.24 TFLOPS).
- shared vs private buffer read bandwidth: 535.0 vs 543.8 GB/s (+1.6% noise).

## Pitfalls [S/M]
- Default MSL is fast-math + `-ffp-contract=fast`; `mathMode=.safe` still contracts — use the pragma.
- Set `languageVersion = .version4_0` explicitly (defaults from deployment target; Metal 4 features vanish).
- One `MTL4Compiler` per device on macOS 26.5; don't capture pipeline serializer concurrently; legacy
  `MTLCounterSampleBuffer` can return zeros on macOS 26 (use MTL4CounterHeap); MTL4 resources need explicit
  residency sets and barriers.
- `simdgroup_matrix` is 8×8 only; hidden `__metal_simdgroup_matrix_8x8_*` BOUNDS_CHECK_BOTH crashed the
  Metal compiler (rc=138, compile-only) — never use.
- MPP int4b/uint4b quantized matmul and cooperative_tensor epilogue paths compile; runtime unverified.
- M4 MPP/TensorOps run on shader cores; fp8/Metal 4.1 is macOS 27 only; no M5 neural accelerators.
