# Goal: undocumented / untested Metal features with clear inference gains (M4 Max)

## Requirements
1. Find Metal (GPU) features relevant to inference (matmul/MMA, memory streaming, launch/compile,
   determinism/numerics, instrumentation) that are poorly documented or untested on this Mac.
2. Never risk a kernel panic:
   - static header/dyld/strings inspection and compile-only (`xcrun metal`) probes first;
   - runtime probes only via `probes/harness/ixprobe` (GPU lease, idle gate), one at a time,
     short (<2 s active work), tiny valid descriptors first, public Metal API only, no private
     IOGPU/AGX/ANE runtime calls, no sudo, no system-setting changes;
   - every new probe compiled with `taskpolicy -b nice -n 19` and run through a timeout/child guard;
   - cap buffers <=1 GiB; never repeat the 56 GiB memory-touch probe;
   - after any crash, stop, inspect logs, blacklist the feature.
3. Every number tagged [M] measured, [S] source, [E] estimate; record baseline and variant.
4. "Clear gain" = a reproducible measured improvement (speed/tok/s/mm/s >=5% beyond noise, or a
   correctness/determinism/rounding gain, or a large cold-start reduction) that survives a second run.
5. Deliverables: `probes/results/METAL-UNDOC.md` (methods, raw numbers, verdict per feature),
   `probes/results/METAL-*.txt` raw outputs, packet card `packets/R-METAL-UNDOC.md`, updates to
   `spec/05-hwmodel-search.md`/`spec/13-research-gaps.md` where relevant, scratch cleanup, commit/push
   only own files after `git pull --rebase`.
6. Agent comms: read/append `.comms/log.md`, ping ix-lean with rex for anything needed; ix-metal owns
   the GPU lease and Metal probes.

## Candidate queue (safe order)
- [x] Float control: `MTLCompileOptions.mathFloatingPointFunctions = .precise` vs `.fast`,
      `mathMode`, `preserveInvariance`, `-ffp-contract` / pragma contract.
- [x] MPP `matmul2d` `relaxed_precision=true` vs false: no speed gain (interleaved AB).
- [x] `MTLBinaryArchive`: 16 heavy kernels cold 134.67 ms → archived 0.83 ms (~162×).
- [x] `MTL4PipelineDataSetSerializer` / `MTL4Archive`: documented from source; classic `MTLBinaryArchive`
      runtime probe delivered the same cold-start win (162×), MTL4 serializer left as future runtime test.
- [x] Buffer storage modes (`shared` vs `private`) read bandwidth: no gain (535 vs 544 GB/s).
- [x] `MTL4CommandQueue` vs classic: empty p50 100→64 µs; 8-dispatch step 142→71 µs (2.00×).
- [x] Blit-compute overlap 1.098×; MTLIO batched loads 79.37 vs 8.15 GB/s (9.74×).
- [x] Static/compile-only: bf16 native `bfloat`; int4b MPP compiles; convolution/coop compiles; no 16x16 simdgroup.
- [x] `MTLMathFloatingPointFunctions` speed cost measured; MTL4 counters/serializer documented from sources.
- [x] MTL4 ML encoder/tensor view pools documented as low-value/untested for custom kernels (METAL-WEB.md).

## Status: COMPLETE (2026-12-22, commit 73bc133 + docs 2223e1a)

## Final evidence
- `probes/results/METAL-UNDOC.md` — full results, raw numbers, verdicts, pitfalls.
- `probes/results/METAL-STATIC.md` — 90 compile-only probes; `METAL-WEB.md` — primary-source survey.
- Clear measured gains [M]: precise math functions (tanh max ULP 403→1, tiny tanh fixed; 2.83× tanh
  cost) + pragma fp contract(off) (separate 1024/1024); MTL4 host stack (8-dispatch sync step
  142.1→71.0 µs = 2.00×; empty commit 100→64 µs p50); MTLBinaryArchive heavy kernels (134.67 ms →
  0.83 ms = ~162×); MTLIO batched loads (8.15→79.37 GB/s = 9.74×); native `bfloat` runtime
  (simdgroup 12.95 TFLOPS, MPP bf16 15.16 TFLOPS @4096³ ≈ fp16 15.24); blit-compute overlap 1.098×.
- No clear gain [M]: MPP relaxed_precision (interleaved AB within 2%); shared vs private storage
  (535.0 vs 543.8 GB/s). Static-only hazards documented (hidden BOUNDS_CHECK_BOTH compiler crash,
  bfloat vs bfloat16, languageVersion default, MTL4Compiler concurrency, counter sample buffer zeros).
- Safety: all runtime probes via `probes/harness/ixprobe` GPU lease; no kernel panic/GPU reset; lease
  free; scratch cleaned; committed/pushed 73bc133 and docs 2223e1a.
