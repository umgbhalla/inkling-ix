# ENGINE-ATTRES-BCAST — broadcast attn_res reduction and softmax weights [M]

Date: 2026-12-22. Owner: ix-metal. Files: `engine/kernels/stream.metal`
(`attn_res`, `attn_res_norm`). Base: `origin/main` `5a88fe0` (chunk-128 prompt + parallel planner).

## Change
In both kernels every one of the 768 threads recomputed the identical per-query reductions
over the 24 SIMD groups, `r[n]`, logits `e[n]`, `top`, softmax `z`, `exp(e-top)` and the
`p *= r` scale. Only the 3 per-channel vectors `x[n]` differ between threads. Now thread 0
computes those scalars in the **same sequential order** (same loop bounds, same 24-group
`part` sum order, same `float3`/`float` ops and `exp`) and publishes `pS[nsrc]` / `zS`
through threadgroup memory; all threads then do only `o += p * x[n]` and the final
division. `attn_res_norm` also shrinks `part` from `float4` to `float2` (the two query
components actually used). Arithmetic for every output is bit-identical.

`attn_res` additionally has a uniform branch for `nq == 2` (skip the unused third query
accumulator; no third output is written) and `nq == 1`. Kernel ABBA: bcast2 vs bcast1
was 1.027/1.019x on `res2`, 0.999/1.034x on `res3`, 1.004/1.019x on norm with hash-equal
outputs (`METAL-perf2-attnres-bcast1-vs-bcast2-kernel`).

## Isolated kernel ABBA (hash-equal) [M]
`probes/metal-undoc/attn_res_ab.swift`; 1 threadgroup x 768, nsrc=5, add slot 4,
hash over full output buffer. Baseline old vs final bcast2:
```
METAL-perf2-attnres-bcast2-kernel-ab (clean=1, 2 runs)
run1: res2 23.24 -> 16.57 us (1.403x), res3 24.35 -> 18.23 us (1.335x), norm 16.66 -> 10.10 us (1.650x)
run2: res2 22.54 -> 16.55 us (1.362x), res3 25.19 -> 18.64 us (1.351x), norm 12.48 ->  9.21 us (1.355x)
HASH res2/res3/norm true in both runs
```
Rejected kernel-only attn_res specialization (without broadcast): `res2 1.004x`,
`res3 1.046x`, `norm 0.984x` (reverted, `METAL-perf2-attnres-kernel-ab`).

## Engine gates on latest origin [M]
- Full 26-token trace **byte-identical** to `origin/main` `5a88fe0` baseline
  (`METAL-perf2-engine-attnres-final-trace`, `TRACE_IDENTICAL=0`); 128 greedy IDs match
  (`METAL-perf2-engine-attnres-final-ab`, `IDS_MATCH_BASE`). Earlier full trace on
  `03c3c6a` also byte-identical (`METAL-perf2-engine-attnres-bcast2-trace`).
- Profile on `5a88fe0` with/without the patch (`METAL-perf2-engine-attnres-final-profile`,
  clean=1), stages:
  ```
  base: attn_res 0.675 ms 52 x 13.0 us, attn_res_norm 0.631 ms 44 x 14.3 us, stages 16.175 ms
  new:  attn_res 0.582 ms 52 x 11.2 us, attn_res_norm 0.619 ms 44 x 14.1 us, stages 16.060 ms
  ```
  Stage saving ~0.115 ms (attn_res -13.8%, attn_res_norm -1.9%).
- Clean paired engine A/B on `b53cc2e` (decode path identical; stream.metal unchanged,
  `METAL-perf2-engine-attnres-bcast-ab`, clean=1, BASE/NEW/NEW/BASE):
  ```
  BASE 65.5 tok/s 15.27 ms wall 15.26 ms GPU
  NEW  66.0 tok/s 15.15 ms wall 15.14 ms GPU
  NEW  65.9 tok/s 15.16 ms wall 15.15 ms GPU
  BASE 65.5 tok/s 15.26 ms wall 15.25 ms GPU
  ```
  => +0.45 tok/s (+0.7%), -0.11 ms GPU/token.
- Later paired runs on `5a88fe0` (`...-final-ab`, `...-final-ab2`) overlapped a transient
  system-wide slowdown (all runs 50-57 tok/s, old-40d control still 65.2 when uncontended,
  `METAL-perf2-engine-sanity-bins`); those runs are not used for decode claims but confirm
  ID equality. The stage profile above was taken at normal speed (64.9/64.4 tok/s).

## Rejected attention_all micro-variants (trace/hash-gated, reverted) [M]
- exp computed on lane 0 + `simd_shuffle`: hash-equal, old 43.04 -> new 44.29 us
  (**0.972x**; `METAL-perf2-attn-exp-kernel-ab`). Reverted; all-lane exp is cheaper than
  shuffle serialization.
- Manual 2x unroll of both score and V loops (same FP order): hash-equal, 42.00 -> 44.13 us
  (**0.952x**; `METAL-perf2-attn-u2-kernel-ab`). Reverted; added code/registers lose.
- Incremental `row += 8; if (row >= RING) row -= RING` replacing `j % RING` in both
  attention_all loops: hash-equal, 43.13 -> 44.63 us (**0.966x**;
  `METAL-perf2-attn-incrow-kernel-ab`). Reverted; compiler's constant modulo schedule wins.
