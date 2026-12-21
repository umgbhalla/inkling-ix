```text
id:         R-METAL-UNDOC
level:      L4
module:     ix-hwmodel / ix-metal
status:     closed (research campaign; actions listed in results)
owner:      ix-metal
depends:    —
produces:   probes/results/METAL-UNDOC.md, METAL-STATIC.md, METAL-WEB.md, probes/metal-undoc/*
acceptance: clear measured gains or no-gain verdicts with [M]/[S] evidence; no kernel panic; ixprobe runs clean
branch:     —
```

# R-METAL-UNDOC — metal features campaign findings

Full details, raw numbers, sources and pitfalls: `probes/results/METAL-UNDOC.md` (+ `METAL-STATIC.md`,
`METAL-WEB.md`, `probes/metal-undoc/`). All runtime probes ran via `probes/harness/ixprobe` GPU lease;
no kernel panic or GPU reset occurred; total GPU run wall 0.97 s + 4.50 s.

## Clear gains [M]
1. **Exactness compiler controls:** `mathFloatingPointFunctions=.precise` drops tanh max error 403→1 ULP,
   exp 6→1, rsqrt 1→0, and fixes tiny tanh (fast returns 0 for x≤1e-8; precise accurate to 1e-38).
   `#pragma clang fp contract(off)` makes `a*b+c` match separate fmul+fadd bits 1024/1024 (no FMA
   contraction). Cost: precise tanh 2.83× slower, exp 1.42× slower (99.86→35.24 / 136.4→95.84 Gelem/s).
2. **Metal 4 submission stack:** classic vs MTL4 empty commit p50 100.0→64.0 µs; 8-dispatch sync step
   p50 142.1→71.0 µs (**2.00×**), p99 234→185 µs.
3. **MTLBinaryArchive:** 16 heavy kernels cold pipeline creation 134.67 ms → archived load+create 0.83 ms
   (**~162×**; archive 541,616 B; create cost 160.9 ms one-time). Trivial kernels only ~1.1×.
4. **MTLIOCommandQueue batched loads:** 128 MB POSIX read+copy 16.46 ms (8.15 GB/s) vs 16 concurrent
   MTLIO loads 1.69 ms (**79.37 GB/s, 9.74×**) — warm page cache.
5. **Native bfloat:** `bfloat` (not `bfloat16`) works in MSL 4.0; simdgroup bfloat→f32 correct
   (out0=16390) at 12.95 TFLOPS vs half 15.61; MPP bf16 15.16 TFLOPS at 4096³ ≈ fp16 15.24. Corrects
   earlier "bf16 must be emulated" claim; capability gain, no speed win over fp16.
6. **Blit/compute overlap (modest):** 2-queue concurrent 82.5 ms vs sequential 90.6 ms = 1.098×.

## No clear gain [M]
- MPP `relaxed_precision=true` vs false (interleaved AB): 1024³ 8.04 vs 8.22, 2048³ 10.04 vs 9.93,
  4096³ 15.24 vs 15.18 TFLOPS — no M4 speed gain; L4 precision knob only.
- Buffer storageMode shared 535.0 vs private 543.8 GB/s (+1.6%, noise).

## Pitfalls / static findings [S/M]
- Default MSL is fast-math + `-ffp-contract=fast`; `mathMode=.safe` still contracts; pragma contract(off)
  is required. `languageVersion` defaults from deployment target — set `.version4_0`.
- Hidden `__metal_simdgroup_matrix_8x8_*` BOUNDS_CHECK_BOTH crashed the Metal compiler (rc=138,
  compile-only) — never use. `simdgroup_matrix` is 8×8 only.
- One `MTL4Compiler` per device (concurrent instances heap-corrupt on macOS 26.5, fixed 27b5); don't
  capture pipeline serializer concurrently; legacy MTLCounterSampleBuffer timestamps can return zeros on
  macOS 26 (use MTL4CounterHeap); MTL4 resources need explicit residency/barriers.
- MPP int4b/uint4b quantized matmul paths and cooperative_tensor epilogue/chaining compile; runtime
  unverified.
