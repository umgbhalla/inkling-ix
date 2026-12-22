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

## Deep dives (all in `probes/results/`)
- `METAL-PERF2-STATIC.md`: cooperative-tensor rules/reductions/chaining compile recipes; int4b host
  tensor rules; function constants/static extents AIR effects; local G16 ISA disassembly unavailable
  with stock tools.
- `METAL-PERF2-CODEGEN.md`: compile-only G16 ISA via pipeline JSON + `metal-tt -arch applegpu_g16s` +
  `xLPMG/agx-disassembler`; offline MPP lowering unavailable; few-row 8×8 simdgroup MMA is the proven
  M4 batched-decode lever (llama.cpp #29869); avoid MPP fusion at M=1/attention.
- `METAL-PERF2-MEMORY.md`: bytesNoCopy wires the whole wrapped range on first GPU use; cold mmap
  slow (~2 GB/s); residency idle-unwire ~1–2 s needs heartbeat/sharding; never wrap same pages in two
  MTLBuffers; no public buffer cache hints; preallocate/in-place KV; power/clock 1.45–3.8× swing.
- `METAL-PERF2-WEB.md`: broad primary-source/third-party survey (MPP, int4b, fences/visibility,
  aliasing, bf16 cast bugs, static extents, disassembly, MTL4).
- `PERF2-IXLEAN-KERNELS.md`: block-code layout coordination + GEMV probe plan; head-screen bound/FP
  hazards; ix-lean real activations now favor 5-bit head screen (median 2 rows on 26 positions).
- `METAL-PERF2-HEADSCREEN.md`: 5-bit head screen GPU on real activations. Fast-packed 5f
  (4 lanes/block, 8 codes/lane from 5 bytes) reads 317MB at 481GB/s: screen 674us vs raw 1861us
  (2.76x), parallel reduce 42us, pipelined 717 vs 1812us = **2.53x** with conservative gamma
  margin + outward rounding; median 5 candidates, p90 149, max 3926, winner kept 471/471, gather
  bit-exact.
  Formal certificate/softcap/Gumbel hardening still required.
- Integrated screen runtime `probes/metal-undoc/head_screen_cli.swift` + `ref/ixref/head_screen.py`:
  formal outward hnorm interval (`2^-40` double-sum nudge + f32 nextUp), greedy/final pipelines and
  NaN/Inf/overflow fallback; E2E on 471 real positions matches CPU reference greedy 471/471,
  softcap+T=0.7+Gumbel 471/471, corrupted-table fallback 471/471; batch=16 CLI 386/401ms vs CPU
  reference 30.75s both profiles (~39x; `METAL-PERF2-HEADSCREEN.md`).
- Engine drop-in `engine/kernels/head_screen.metal` + recipe `head_screen_engine_binding.md`:
  GPU-only outward hnorm, fast-packed 5f screen, parallel reduce/compact, 32-lane engine-order
  gather, indirect guarded fallback, pick; single concurrent encoder+barriers 471/471 normal and
  corrupted-table fallback 471/471 vs CPU reference; waiting on ix-lean to wire Engine.swift.
- `ENGINE-HEADSCREEN.md`: wired certified 5-bit head into `engine/Engine.swift` (+ `engine/build_head.py`);
  128/128 greedy IDs identical to `72e32f1`, decode 32.3 → 33.5–33.6 tok/s (30.88 → 29.78 ms GPU/token),
  check.py/loss.py clean.
- `ENGINE-ATTENTION-BARRIER.md`: head table fingerprint (refuse mismatch, full-head fallback
  when missing); attention_all (kv_store+query+attention) and wo_conv fusions are trace-identical,
  ~+0.3% tok/s; barrier microbench (memoryBarrier ~3us, fences unordered within encoder) and
  remaining fusion/overlap candidates listed.
- `ENGINE-ATTN-NORM.md`: fused single-query attn_res+rms_norm on 44 no-bank sites; full trace
  byte-identical, 128/128 IDs, clean A/B 62.6/62.5 -> 63.5/63.5 tok/s (15.96 -> 15.72 ms GPU).
- `ENGINE-LONGCTX-SWIGLU.md`: attention_all uses device score buffer for global pos>1023
  (1028-token prompt matches old kernels; short trace byte-identical, no regression);
  swiglu+quant_nvfp4 fusion tested but slower (59.7 vs 63.4 tok/s, 8x72 thread starvation),
  reverted.
- `ENGINE-CTRL-GEMV-ENVFP4.md`: controller_up+norm rejected (61.0 vs 63.2 tok/s, threadgroup
  starvation); dense gemv4 neutral (63.5 vs 63.6, trace identical); E-NVFP4-DOT independently
  verified 63.3/63.5 -> 65.8/65.8 tok/s (+3.8%, trace identical) and landed; unroll 3/12 slower.
- `ENGINE-ATTN-OPT.md`: profile of edb400b (expert_nvfp4 3.96, dense 3.46+0.64, wo_conv 1.57,
  attention_all 1.10 ms); attention_all parallel KV/Q halves + guarded rel/bias bit-identical,
  stage 1.103->1.060 ms (e2e neutral); wo_conv2 rejected neutral.
- `ENGINE-BANKRES.md`: fused bank attn_res pair rejected (64.8-65.1 vs 65.5-65.8 tok/s;
  attn_res total 0.648->0.736ms, trace identical); wo_conv unroll6 neutral.
- `ENGINE-E4M3-DECODE.md`: in-register E4M3 scale decode verified bit-exact for all 256 bytes
  but slower (63.7-63.8 vs65.2-65.7 tok/s; expert_nvfp4 3.96->4.12ms, expert_mxfp8
  0.585->0.855ms); table L1 hits win. Reverted.
- `ENGINE-EXPERT-SHX.md`: caching shared expert input x in 9KB threadgroup shared memory was
  trace-identical but much slower (expert_nvfp4 3.97->7.87ms, 52.2 vs65.6 tok/s) due occupancy
  loss; reverted. (One transient system GPU slowdown noted/discarded.)
- `ENGINE-MERGE-VERIFY.md`: independent review/verification of int/startup-live (MAP_SHARED
  weights, ixprobe exit/lease wake, bounded local KV rings 1.61GB->0.436GB at cap8192): trace
  byte-identical, 128 IDs, check/loss unchanged; kv_layout + kv_ring tests pass; decode neutral.
- `ENGINE-MERGE-VERIFY.md` extras: head_screen5f aligned-load and attention_all hybrid shared
  score variants were trace-identical but not reproducible gains (hybrid kernel 43.12->44.25us);
  reverted; merged-tree decode A/B from merge-ab remains authoritative (external direct-ix GPU
  overlap noted for later runs).
- `ENGINE-BATCH-PROMPT-VERIFY.md`: merged chunk-32 batched prompt (40d3d99) verified trace
  byte-identical/128 IDs; prompt 26 tokens 0.61->0.28 s; decode 65.6 tok/s. Rejected neutral
  head_screen5f unroll9 (1.005x), 4-row (0.990x), expert_mxfp8 unroll12; caught invalid attention
  RING bitmask (RING=1056 not power of two) via hash check and reverted.
- `ENGINE-ATTRES-BCAST.md`: broadcast attn_res/attn_res_norm reductions and softmax weights done once
  in thread 0 through shared memory (same arithmetic order); bit-identical full trace and 128 IDs;
  isolated kernel hash-equal 1.36-1.46x res / 1.35-1.65x norm; engine profile attn_res 0.675->0.582ms,
  attn_res_norm 0.631->0.619ms on latest main; clean paired A/B +0.45 tok/s (65.5->66.0, -0.11ms).
  Rejected hash-equal attention_all variants: lane0 exp+shuffle (0.972x), manual unroll2 (0.952x),
  incremental RING row (0.966x).
- `ENGINE-DISPATCH-OVERHEAD.md`: empty-kernel dispatch floors (2304 groups 10.5us, 200058 groups 293us)
  and memory bandwidth of head_screen (~482 GB/s)/gemv (~493 GB/s) show remaining big stages are near
  the hardware ceiling; rejected hash-equal attention_all bf16 shared caches (0.970x).
- `ENGINE-ATTN-NORM-CACHE.md`: attention_all current-key split + incremental RING row + rel unroll
  (hash-equal 1.05-1.09x kernel, profile stage 1.084->1.032ms, trace identical) and rms_norm/pair_norm
  9-value register caching (hash-equal 1.34-1.37x / 1.67-1.75x; stages 0.402->0.300ms, 0.284->0.234ms;
  trace identical, 128 IDs match; clean profile 15.640ms stages / 67.1 tok/s). Rejected hash-equal
  attention variants: shared local scores, shared/tid0/explicit/loop r. Leaves wo_conv/head_screen to
  ix-lean/ix-astra; rebase on new sum-order gate after merge.
- `ENGINE-ATTN-NORM-CACHE.md` sec 4: attn_res/attn_res_norm per-source reductions now run in
  parallel lanes (same per-source order) and norm write pass caches 9 uS values; hash-equal
  1.08-1.14x res/norm; clean paired A/B +0.43 tok/s (-0.095 ms GPU), profile attn_res 0.527ms,
  attn_res_norm 0.547ms; trace identical + 128 IDs.
- New sum-order/head gate `f88f664` rebase verified: bit-identical trace vs `f88f664`, 128 IDs
  match, check.py final y error 0.7282, loss 1.1171 vs ref 1.1144 (top1 .840, KL .00318).
  `ENGINE-ATTN-NORM-CACHE.md` sec 5.
- `ENGINE-PROMPT-ATTN.md`: prompt `attention` kernel hoists `a.dynamic` out of both loops,
  incremental RING row wrap for local layers; output-hash-equal isolated 1.04-1.08x, long
  1208-token chunk `ix state` byte-identical, decode trace identical. Rejected shared local
  score buffer (isolated faster but engine prompt 4.64 vs 3.87s / attention stage 78 vs 54ms,
  occupancy loss), row-only (superseded), attention_all hoist (decode neutral/slower).
- Prompt attention hoist rebased cleanly onto `3b7eaed` (drafting): trace identical, 128 IDs
  match, long-chunk state identical, check.py 0.7282, loss 1.1171 vs 1.1144.
- `ENGINE-PROMPT-ATTN.md` sec 3: local prompt attention layers always have dist<=1023
  (Engine first=pos+1-window), so the always-true `if (dist<1024)` bias guard is removed from
  the local branch; output-hash-equal isolated 1.19-1.21x local (global 1.01x), long 1208-token
  state and decode IDs identical. Rejected attn_res shuffle broadcast (0.91-0.98x) and
  attention_all hoist+no-guard (isolated 1.02-1.09x but engine A/B neutral).
- `ENGINE-ATTN-LONGWINDOW.md`: attention_all local layers drop always-true dist guard, wrap
  rows, store local scores in shared[1024]; global layers split score loop at pos-j=1024 to drop
  per-key guard. Output-hash-equal isolated pos1200 local 1.142x, dyn1 1.100x, pos512 1.128x,
  pos57 1.028x; trace + 1208-token state + long decode IDs identical; paired A/B under heavy
  throttling still NEW faster in 5/6 pairs (+3.5% avg). Targets 40 tok/s long-context decode.
- Long-window attention_all rebased onto `498ee5a` (thin expert merge): trace/IDs/1208-token
  state/long decode IDs identical, check.py 0.7282, loss 1.1171 vs 1.1144.
- `ENGINE-ATTN-NORM-CACHE.md` sec 6: rms_norm caches weights wv[9] (isolated 1.39-1.71x,
  profile 0.306->0.182ms, -40%); attn_res_norm caches weights + unrolls 24-part sum (isolated
  norm 1.12-1.39x, profile 0.519->0.427ms, -18%); controller_up vector ushort4/float4 loads
  (isolated 1.02-1.07x). Trace/128 IDs/loss identical; profile 67.5 tok/s/14.74ms, stages
  15.605ms. Rejected query kernel unroll/explicit variants (mixed 0.94-1.06x).
- Stream weight-cache/controller commit rebased onto `0e9ba72`: trace/IDs/check/loss identical;
  clean paired run BASE 67.0 tok/s/14.93ms vs NEW 68.1 tok/s/14.66ms (-0.27ms).
- `ENGINE-PROMPT-ATTN.md` sec 4: prompt attention global layers split score loop at
  j+1024<=pos (no bias) vs bias suffix, removing per-key guard; output-hash-equal isolated
  1.19-1.26x dyn1 long context, local unchanged; decode trace/128 IDs/1208-token state/long
  decode IDs identical, check 0.7282, loss 1.1171 vs 1.1144.
- `ENGINE-ATTN-LONGWINDOW.md` sec 2: `#pragma clang loop unroll_count(2)` on attention_all
  phase-2 score/V loops; output-hash-equal isolated pos1200 1.156-1.223x local / 1.158-1.160x
  global, pos512 1.126-1.144x, pos57 1.022-1.037x; long decode profile attention_all
  5.701->4.935ms (-13.4%), short profile 1.074->1.050ms, short A/B neutral; trace/128 IDs/
  1208-token state/long decode IDs identical, loss 1.1171 vs1.1144. Rejected rel/rscale float4.
- `ENGINE-PROMPT-ATTN.md` sec 5: prompt attention phase-2 loops get unroll_count(2);
  output-hash-equal isolated local 1.15-1.29x, global 1.10-1.19x; decode trace/128 IDs/
  1208-token state/long decode IDs identical, check 0.7282, loss 1.1171 vs 1.1144.
- `ENGINE-ATTN-LONGWINDOW.md` sec 3: unroll_count(4) in attention_all + prompt attention;
  output-hash-equal decode long 1.067-1.091x, prompt 1.062-1.110x, decode short neutral;
  long pos1196 attention_all 4.935->4.407ms (-0.528ms); gates trace/IDs/state/loss identical.
  Rejected unroll8 (decode short -3-4%, mixed long).
- `ENGINE-PROMPT-ATTN.md` sec 6-7: prompt attention unroll8 (attention_all stays u4) gives
  output-hash-equal 1.02-1.10x prompt; attn_res/norm nsrc/output loops unroll2 hash-equal
  res2 1.02-1.12x, res3 1.01-1.03x, norm 1.02-1.04x; gates trace/128 IDs/1208 state/long
  decode IDs identical, loss 1.1171 vs1.1144. Rejected attention_all phase1 hoist (neutral).
- Prompt-u8/attn_res-u2 commit rebased onto `76c31ea` (drafter merge): trace/128 IDs/
  1208-token state/long decode IDs identical, check 0.7282, loss 1.1171 vs1.1144.
- `ENGINE-PROMPT-ATTN.md` sec 9: prompt kv_store hoists dynamic branch and unrolls 4-tap
  conv; hash-equal K/V isolated dyn0 1.040-1.057x, dyn1 1.081-1.104x; trace/128 IDs/
  1208-token state/long decode IDs identical, check 0.7282, loss 1.1171 vs1.1144.
- `ENGINE-ATTN-NORM-CACHE.md` sec 8: attn_res/norm nsrc/output loops unroll2->4; hash-equal
  res2 1.020-1.024x, res3 1.011-1.012x, norm 1.022-1.023x; gates trace/128 IDs/1208-token
  state/long decode IDs identical, check 0.7282, loss 1.1171 vs1.1144.
- `ENGINE-ATTN-SHORT.md`: attention_all rel/bias outer distance loop unroll_count(2)
  (hash-equal isolated short pos57 1.23x, pos153 1.16x, pos256 1.05x, long neutral) and
  prompt query distance loop unroll2 (1.03-1.06x); clean paired A/B BASE 67.58 tok/s/14.785ms
  -> NEW 68.75 tok/s/14.54ms (-0.245ms, +1.18 tok/s), profile attention_all 0.809ms,
  decode 69.8 tok/s/14.28ms; trace/128 IDs/1208 state/long decode IDs/check/loss identical.
- `ENGINE-ATTN-SHORT.md` sec 2: attention_all rel/bias outer loop unroll4 (fully covers max 4
  iterations); hash-out equal pos256 1.20x, pos512 1.16x, pos1200 1.15-1.17x, pos57 1.04x;
  long pos1196 attention_all 4.407->3.654ms (-17%, -0.75ms), short profile 0.803ms; gates
  trace/128 IDs/1208 state/long decode IDs/check/loss identical; short A/B throttled/noisy.
- `ENGINE-MICRO-REJECTS.md`: reprofile a27a9e2 (69.5 tok/s/14.33ms; long attention_all 3.661ms
  at 2.91s prompt); rejected hash-equal epilogue unroll (neutral), attention_all rel shortpath
  (slower), V-loop unroll8 (short regression), query relvec/d4 (neutral/slower), attn_res u8
  (slower), controller shared h (slower), prompt attention u16 (neutral/slower). Fixed
  attention_long_ab/attention_phase_ab history buffers to PAST=32 slots.
- `ENGINE-MICRO-REJECTS.md` b33 section: fresh b33 worktree reprofile 69.5 tok/s/14.33ms,
  long attention_all 4.055ms; gates check 0.7282, loss 1.1171 vs1.1144, chunk state identical;
  retry A/B throttled 25-37 tok/s (base31.7 vs new32.2). Rejected hash-equal query r-loop u4,
  attention_all phase1 kw/vw vector+hoist, and V-load-before-exp prefetch.
- `ENGINE-MICRO-REJECTS.md`: 87da49d reprofile 69.8 tok/s/14.26ms, attention_all .779ms,
  check 0.7282/loss 1.1171 vs1.1144; rejected warp-shuffle source sums (res slower, norm
  +3% only).
- `ENGINE-MICRO-REJECTS.md`: fresh 5f4eb6e reprofile 68.7 tok/s/14.49ms (long 2.85s,
  attention_all 3.615ms), gate 69.2 tok/s/14.44ms with check 0.7282/loss 1.1171 vs1.1144
  and chunk-state identical; rejected query shared-r (0.80-0.88x short, neutral long).
- `ENGINE-MICRO-REJECTS.md`: 78bb5e9 reprofile 68.7 tok/s/14.51ms, attention_all .782ms;
  rejected query tau-branch split (mixed/neutral 1.06/0.89x short, ~1.0 long).
- `ENGINE-ATTN-NORM-CACHE.md` sec 9: controller_up vector load loop unroll_count(8) vs full16
  hash-equal isolated 1.128x (u4 1.082x); profile controller_up .350->.295ms (-16%);
  gates trace/128 IDs/1208 state/long decode/check/loss identical.
- `ENGINE-MICRO-REJECTS.md`: 27a39a3 reprofile 69.4 tok/s/14.35ms (controller_up .292ms;
  long 2.77s attention_all 3.642ms); rejected prompt attention mixed unroll (score u4/V u8
  neutral, score u8/V u4 slower).
- `ENGINE-MICRO-REJECTS.md`: 2e6398c reprofile 68.7 tok/s/14.50ms; rejected controller
  unroll6 (0.944x) and unroll12 (mixed 1.004-1.047x); kept u8.
- `ENGINE-MICRO-REJECTS.md`: 724d62b reprofile 68.5 tok/s/14.56ms; rejected attention_all
  rel 16-term inner-loop partial unroll u8 (0.82-0.88x) and u4 (0.64-0.88x); kept full.
- `ENGINE-MICRO-REJECTS.md`: 3496eeb reprofile 69.9 tok/s/14.25ms, gates pass (check .7282,
  loss 1.1171 vs1.1144, chunk state identical); rejected attn_res inner-sum partial unrolls
  (norm u8/u4 ~0.96-0.98x;
  res u8/full mixed or ~0.99x).
- `ENGINE-MICRO-REJECTS.md`: 9c54edb fresh reprofile 68.8 tok/s/14.48ms (long 2.82s
  attention_all 3.745ms), gate 69.2 tok/s/14.45ms with state chunk identical/check .7282/
  loss 1.1171 vs1.1144; no new engine code gain adopted.
- `ENGINE-MICRO-REJECTS.md`: 9d5b9ab micro 8-part shared reduction unroll in rms_norm/
  pair_norm/attn_res_norm neutral (0.993-1.006x); rejected.
- `ENGINE-MICRO-REJECTS.md`: prompt attention shared local scores retested on current kernel:
  hash-equal but 0.966-0.999x dyn0, neutral; kept device score buffer.
- `ENGINE-MICRO-REJECTS.md`: b0eeb15 reprofile 69.7 tok/s/14.29ms, gate 69.0 tok/s/14.48ms
  check .7282/loss 1.1171 vs1.1144 chunk state identical; rejected attention_all local-only
  barrier (neutral/mixed).
- `ENGINE-MICRO-REJECTS.md`: ebd127d fresh reprofile 68.9 tok/s/14.47ms (long 2.74s
  attention_all 3.696ms), gates pass.
- `ENGINE-MICRO-REJECTS.md`: attention_all shared 2048-score buffer tested; ~1% mixed
  (0.991-1.060x) + cap limit; rejected.
- `ENGINE-MICRO-REJECTS.md`: edba421 reprofile 69.6 tok/s/14.31ms (long 2.66s attention_all
  3.677ms), gates pass; rejected attention/attention_all ring-wrap loop split (mixed/neutral).
- `ENGINE-ATTN-NORM-CACHE.md` §10: attn_res/attn_res_norm explicit scalar x0..x4 registers
  instead of dynamic x[5] -> hash-equal isolated 1.16-1.28x res2, 1.21-1.24x res3, 1.16-1.19x
  norm; engine attn_res .582->.498ms, norm .480->.429ms; gates pass.
- `ENGINE-MICRO-REJECTS.md`: attention_all score-loop-only unroll8 neutral/mixed
  (0.963-1.027x); kept 4.
- `ENGINE-ATTN-NORM-CACHE.md` §11: attn_res/norm explicit scalar softmax e0..e4 registers in
  tid0 -> hash-equal isolated ~1.02-1.03x res2/norm, res3 mixed 0.965-1.192x; gates pass.
- `ENGINE-MICRO-REJECTS.md`: 9d2976b fresh reprofile 68.5 tok/s/14.53ms (long 2.44s
  attention_all 3.662ms), gates pass; rejected conv_chunk explicit past scalars (neutral);
  added conv_ab.swift harness.
- `ENGINE-MICRO-REJECTS.md`: attention_all explicit shared K/V bf16 CSE neutral (0.999-1.014x);
  attn_res/norm single-barrier tid0-serial reduction slower (res2 .826-.888x, res3 .808-.850x,
  norm .911-.918x); both rejected.
- `ENGINE-PROMPT-ATTN.md` §12: attention_chunk fuses 3 query heads per KV head (reuse K/V load+widen),
  hash-out/score-equal 1.02-1.05x isolated; engine attention_chunk 37.463->31.156ms (-16.8%),
  long prompt 2.45->2.39s; long state/IDs byte-identical, gates pass. Rejected prompt attend_head
  u6/u10/u12 (0.91-0.997x).
- `ENGINE-PROMPT-ATTN.md` §13: fused attention_chunk unroll_count(6) (from 8): hash-equal
  1.009-1.013x all 6 isolated samples; engine attention_chunk 31.156->30.873ms, prompt stages
  442.825->442.004ms; gates pass (long state/IDs identical).
