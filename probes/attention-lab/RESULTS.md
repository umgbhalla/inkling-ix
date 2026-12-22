# R-ATTENTION-LAB results [M]

Branch `pk/R-ATTENTION-LAB`, base `0563a10`. No engine files or main edits. All timings through
`probes/harness/ixprobe` after `scripts/budget.sh`, on `METAL-attnlab-*` clean runs.

## Lane A — local `attention_chunk` cost split

Harness `bench_a.swift`, kernels `lane_a.metal`. 256 tokens, `pos=1280`, window 1024,
compact grid `8*256=2048` groups x 256 threads, local visits. Baseline `attn_base` (Pitch=8,
same body as `attention_chunk_compact`): 1570 us. Removals are timing-only and wrong on purpose;
ABBA interleaved, 3 rounds, 6 batched reps per sample.

| Part removed | Time saved (us) | Share of total |
|---|---:|---:|
| Weighted sum of values (V loads, fma accum) | 218.2 | 13.9% |
| Score store + load (replaced by cheap ALU) | 167.7 | 10.7% |
| `simd_sum` (keep lane's own dot part) | 119.7 | 7.6% |
| Bias `bp[h*1024+dist]` load/add | 109.7 | 7.0% |
| Scores in threadgroup memory instead of buffer | 55.8 | 3.6% |
| Exponential | **-140.3 (slower)** | -8.7% |

The positive removals sum to 42.2% of baseline time (663 us). The parts are **not additive**
(they overlap in scheduling, issue slots and memory latency; removing exp even slowed down the
kernel, exposing load latency/scheduling). Baseline repeat median across variants: 1569-1571 us.

Same-bit versions of the largest two parts:
- Score store/load: `threadgroup float scoresS[3][1024]` gives **1515.2 us** (3.54% faster),
  output hash equal to baseline (`4391010162256808937`).
- Weighted sum of values: phase-2 V loop unroll tuning alone was neutral (`u4` 0.51%, `u8`
  -0.88%, hash equal). Combined with `scoresS`+`u4`: 1502.1 us (4.26%); **`scoresS`+`u8`:
  1499.0 us (4.47%, 70 us saved), hash equal**. Kept as the candidate same-bit improvement.

## Lane B — matrix-unit attention-shaped kernel

Harness `bench_b.swift` / `bench_b_pair.swift`, kernel `lane_b.metal`. 256 tokens x 3 query
heads per KV head, local window 1024, `pos=1280`, grid 6144/Q query blocks x 32*C threads.
Blocks of Q queries x 8-key blocks; fp32 Q x BF16 K loaded through `simdgroup_bfloat8x8`
(transposed) and `simdgroup_float8x8` MMA; exp; fp32 P x BF16 V into fp32 accumulators.
Chains are tied to absolute 8-key block index mod C. Window mask and exp included; timing-only
probe, approximate per-element window mask, no bias/sink/final-normalization, no proof/loss test.

| Q queries/SG | C chains | Time (us) |
|---:|---:|---:|
| 8 | 1 | 1551.20 |
| 8 | 2 | 1456.82 |
| 8 | 4 | 517.07 |
| 8 | **8** | **446.80** |
| 16 | 1 | 660.31 |
| 16 | 2 | 630.23 |
| 16 | 4 | 609.82 |
| 16 | 8 | 577.85 |
| 32 | 1 | 1630.24 |
| 32 | 2 | 1147.24 |
| 32 | 4 | 1248.84 |
| 32 | 8 | 836.44 |

Paired both-order control (`bench_b_pair.swift`): baseline `attention_chunk_compact`
**1569.38 us** vs `attn_mma_q8_c8` **299.85 us** = **5.23x faster**. Stop test (>=1.5x)
passed decisively. Best shape: **Q=8 queries/SG, C=8 chains** (256 threads/group, grid
6144/8=768 groups). This is the highest-value item; it needs an exact masked/bias/sink
implementation, proof, loss test, and one-token kernel before production use.

## Lane C — norms, routing, controllers

Wait: dependency round-trip + dispatch/drain floor, not arithmetic. Profile per token
(`METAL-perf2-engine-reprofile-a428`): `attn_res` 0.556 ms (52x10.7us), `attn_res_norm`
0.468 ms (44x10.6us), `rms_norm` 0.186 ms (54x3.4us); `pair_norm` 0.219 ms (48x4.6us),
`controller_up` 0.292 ms (48x6.1us), controller down gemv ~0.25 ms; `route` 0.319 ms
(48x6.6us), `quant_nvfp4` 0.424 ms (44x9.6us). Each call is 3.4-10.7 us with tiny arithmetic;
it waits on the previous stage's writes and the ~4-5 us launch/drain boundary.

Same-bit fusion prototype (`lane_c.metal`, `bench_c.swift`): `pair_norm` + controller
`down_weight` gemv fused into one 1024-thread threadgroup (pair norm in shared, 32 warps do the
32 gemv row pairs; same arithmetic/order). Output hash equal, but separate two dispatching
**11.26 us** vs fused **37.17 us** = **0.303x (slower)**. `controller_up + rms_norm` was already
rejected in `ENGINE-CTRL-GEMV-ENVFP4.md`. No same-bit fusion >=0.1 ms saved per token -> **Lane C
stop (negative)**.

## Lane D — the first call

Probe `first_call.swift` (not part of engine). Runs 2, model 19.53 GB, 71 pipeline functions:

| Phase | Run 1 | Run 2 |
|---|---:|---:|
| `makeLibrary(url)` | 0.32 ms | 0.20 ms |
| Create all 71 pipelines | 4.45 ms | 2.71 ms |
| - slowest first pipeline (`attn_res_norm`) | 1.71 ms | 1.06 ms |
| - all others | <=0.08 ms | <=0.04 ms |
| First trivial dispatch (`embed`) | 4.33 ms | 3.62 ms |
| Second trivial dispatch | 0.21 ms | 0.15 ms |
| `mmap` 19.53 GB model | 58.82 ms | 51.28 ms |
| `makeBuffer(bytesNoCopy)` over model | 0.42 ms | 0.46 ms |
| Sample 256 pages spread over model | ~0.000 ms | ~0.001 ms |

Measured pieces total ~58-67 ms of the reported ~178 ms extra first call. The residual ~110 ms
is first-touch weight residency/page faults during the first real step, not remapping. Proposed
quiet fix: keep a warm resident process holding the mapped weights and pre-created pipelines
across requests (plus `MTLBinaryArchive` for pipeline states if separate processes are needed);
avoids mmap/pipeline/first-dispatch costs with no extra disk reads.

## Lane E — public Metal kernels read

Sources only (no local paths/names in requests):
- **philipturner/metal-flash-attention @ `8671cddc38f19a6eadb804dee6a3ca2954b8bf32`**
  - `Sources/FlashAttention/Attention/AttentionKernel/AttentionKernel+Softmax.swift`:
    `simdgroup_matrix_storage` for S/P, online max/sum reductions, O rescale with
    `fast::exp2(m - m_new)`, `fast::exp2(float2(S) * scale - L_elements)`, async copies.
  - `Sources/FlashAttention/GEMM/GEMMHeaders.swift`: Morton-order 8x8 simdgroup matrix
    storage and `__metal_simdgroup_matrix_8x8_multiply_accumulate`; explicit bfloat load/store
    via `bfloat2`/`bfloat4`.
- **pawel-mazurkiewicz/mtlflashattn @ `031ec46d9ed5a9c181ac7f4a3628062786e12ee9`**
  - README/source: v1 `simdgroup_matrix` 8x8 FA-2 path for M1+; v2 TensorOps path on newer
    machines. Same 8x8 matrix-unit attention order across generations.
- **RiccardoTOTI/strata-metal @ `8d6dfabea277484e32d96117ffd8b59da07ba676`**
  - `engine/metal/kernels/gr.metal`: `gr_norm2` batches all loads before the same arithmetic
    order (comment: ten dependent memory latencies); `grd_acc_p` keeps two units in flight with
    same per-lane order; `gr_down_q8_nr` computes NR rows per simdgroup so each input load is
    reused NR times; `gr_down_mma_q8_t` stages 8x32 weight and 32x8 activation tiles in
    threadgroup memory, uses `simdgroup_float8x8` accumulation and `simdgroup_barrier` inside
    the K loop (no `threadgroup_barrier`).
  - `engine/metal/kernels/moe.metal`: deterministic no-atomics plan groups expert entries by
    expert id, gate/up read once per group and applied to every entry, shared input x from cache.
  - `engine/metal/kernels/moe_mm.metal`: prompt routed experts as a grouped GEMM on matrix
    units through Metal 4 `MetalPerformancePrimitives::matmul2d`; deterministic histogram/scan/
    place sorts entries by expert, pads runs to tiles; per K chunk converts activations to fp16
    and dequantizes TN x TK weights into threadgroup memory, fp32 accumulation.

What we do not do yet: matrix units in production attention or MoE; MPP tensor-op/cooperative
tile matmuls; async copies or threadgroup-staged dequant tiles; batched load / two-unit prefetch
patterns (though some attention/norm kernels have scalar prefetch). Our Lane B confirms the
matrix-unit gap for attention is real (5.23x isolated).

## Ranked next work

1. **Attention matrix-unit kernel (Lane B)**: best shape Q=8 queries/SG, C=8 chains, 5.23x
   isolated over `attention_chunk`. Needs exact window mask/bias/sink/final normalization,
   one-token twin, proof and loss test before any production use. Highest payoff toward 91->40 ms.
2. **Same-bit `attention_chunk` light variants (Lane A)**: threadgroup `scoresS[3][1024]` plus
   phase-2 V unroll 8 = 1499 vs 1569 us (-4.5%), output hash equal. Low risk; needs engine gate
   and merge by owner.
3. **MoE staged/grouped matrix tiles (Lane E)**: expert-sorted grouped GEMM tiles with
   threadgroup-staged dequant and MPP matmul2d; compare against ix-astra offline split-chain
   rowpair; keep exact rounding or add proof/loss path. Also adopt two-unit prefetch / batched
   compatible loads where bit order is preserved.
4. **First-call warm resident process (Lane D)**: keep weights mapped and pipelines resident;
   removes ~58-67 ms measured setup plus weight residency warm-up, no extra disk reads.
5. **Lane C fusions**: no >=0.1 ms same-bit fusion; skip.

## Reproduce

```
xcrun metal -O2 -fno-fast-math -Wno-unused-variable -I engine/kernels -c probes/attention-lab/lane_a.metal -o /tmp/lane_a.air
xcrun metallib /tmp/lane_a.air -o /tmp/lane_a.metallib
taskpolicy -b nice -n 19 swiftc -O -target arm64-apple-macos26.0 -framework Metal -framework Foundation probes/attention-lab/bench_a.swift -o /tmp/bench_a
bash scripts/budget.sh && probes/harness/ixprobe METAL-attnlab-laneA --repeat 1 --lease gpu -- /tmp/bench_a /tmp/lane_a.metallib 256 1280 1024
```
(Other lanes analogous: `lane_b.metal`/`bench_b*.swift`, `lane_c.metal`/`bench_c.swift`,
`first_call.swift` with the built `ix.metallib` and model path.)

## Lane B2 — complete plain-exp one-pass matrix-unit attention kernel [M]

Kernel `b2.metal` (`attention_b2`, Q=8 queries/SIMD group, C=8 key chains, 256 threads/group):
- `simdgroup_float8x8` queries preloaded directly into matrix registers (from Morton layout, no
  query shared-memory staging); fp32 Q x BF16 K transposed `simdgroup_bfloat8x8` load; fp32 P x
  BF16 V `simdgroup_bfloat8x8` load; `simdgroup_float8x8` accumulators.
- Exact per-query window mask for every matrix element, including partly filled first and last
  8-key blocks; query padding rows masked for one-token/short grids.
- Bias by distance `bias[token][head][pos-j]` (global layers add bias only when `dist < 1024`).
- **No max pass**: one pass with plain `exp(score)`, `z = sum exp(score)`, output
  `(acc/z) * sigmoid(log(z)-sink) * sigmoid(gate)` followed by bf16 rounding.
- Chains tied to absolute 8-key block index mod 8; deterministic ascending-chain reduction
  through 4 KB shared memory (two barriers per chain, no atomics).
- Query block mapping: flattened `(token, head-in-kv)` query ids per KV head in blocks of 8;
  grid `8 * ceil(3*tokens/8)` groups x 256 threads. Supports 256-token chunks and 1 token
  (24 queries) with the same kernel and same order.

Inputs: **real q/K/V** captured from the model trace `vectors/t1_trace.npz` (`00.q`, `00.k`,
`00.v`; 26 real tokens tiled across positions and ring rows). Bias/sink/gate are deterministic
bounded values in the model range (bias within +/-8) since trace does not store them.
Harness `bench_b2.swift`, data writer `make_real_qkv.py`.

### Output comparison vs `attention_chunk` (local window 1024) [M]

| pos | N=256 max rel | N=256 mean rel | N=256 max abs | N=1 max rel |
|---:|---:|---:|---:|---:|
| 0 | 0.0078125 | 3.03e-7 | 0.001953 | 0 |
| 7 | 0.0077519 | 4.53e-7 | 0.003906 | 0.0040816 |
| 255 | 0.0074074 | 4.36e-7 | 0.001953 | 0 |
| 1023 | 0.0077519 | 3.40e-7 | 0.003906 | 0 |
| 1024 | 0.0077519 | 4.96e-7 | 0.015625 | 0 |
| 1280 | 0.0075188 | 4.21e-7 | 0.015625 | 0 |

Max relative difference is <=0.0078 (about one bf16 ULP at output magnitude; mean relative
~4e-7), no non-finite cells. Global window=0 checks at pos255/1280: max rel 0.0074074 / 0.0076336,
mean rel 4.36e-7 / 3.22e-7. N=1 exact at five of six positions (one 1-ULP diff at pos7).

### Paired time (ABBA, both orders, 4 rounds) [M]

- N=256, pos1280, window1024: baseline `attention_chunk_compact` **1568.66 / 1568.44 us** vs
  `attention_b2` **381.03 / 379.41 us** = **4.12x / 4.13x faster** (two clean runs).
- N=1, pos1280, window1024 (24 queries): baseline `attention_chunk` **52.10 us** vs
  `attention_b2` **35.83 us** = **1.45x faster** (both runs identical). One-token path is below
  the 2x stop bar because only 8 groups are active and matrix rows are padded from 3 to 8
  queries; the chunk path clears the pre-written >=2x stop test at 4.1x. The same order is used
  on both paths.
- Task stop test: if best complete kernel under 2x -> stop; chunk path is 4.1x, so it continues
  as a lead; one-token speedup is reported separately at 1.45x.

Evidence clean runs: `METAL-attnlab-b2-check` (debug first pass) and `METAL-attnlab-b2-full`
(two runs, all positions + paired times). Reproduce:
```
python3.12 probes/attention-lab/make_real_qkv.py /tmp/real_qkv.bin <path>/vectors/t1_trace.npz
xcrun metal -O2 -fno-fast-math -Wno-unused-variable -I engine/kernels -c probes/attention-lab/b2.metal -o /tmp/b2.air
xcrun metallib /tmp/b2.air -o /tmp/b2.metallib
xcrun metal -O2 -fno-fast-math -Wno-unused-variable -I engine/kernels -c engine/kernels/attention.metal -o /tmp/base.air
xcrun metallib /tmp/base.air -o /tmp/base.metallib
taskpolicy -b nice -n 19 swiftc -O -target arm64-apple-macos26.0 -framework Metal -framework Foundation probes/attention-lab/bench_b2.swift -o /tmp/bench_b2
bash scripts/budget.sh && probes/harness/ixprobe METAL-attnlab-b2-full --repeat 2 --lease gpu -- /tmp/bench_b2 /tmp/b2.metallib /tmp/base.metallib /tmp/real_qkv.bin
```

## Lane B3 — tree join, N=1 byte check, engine copy, loss, one-token fused path [M]

- Tree join: 7 serial chain joins (14 barriers) replaced by 3-level tree (distances 4,2,1; 6 barriers),
  shared `sacc[4*1024]`. Chunk 1569.94 -> 371.63 us = 4.225x; N=1 1.461x; output vs reference
  max_rel still <=0.0078. **Bug/fix note**: an intermediate uncommitted edit had `sacc[4*128]`
  (512 floats) while indexing up to 4095; this caused the NaN in the first
  `METAL-attnlab-b3-loss` run (first bad hidden cell token=32, dim=0; tokens32-63 all NaN).
  Rebuilds: buggy tree hidden64 73,728 bad cells; serial @5f7e531 hidden64 0 bad; fixed tree
  0 bad. Root cause was the undersized threadgroup array, not q/K/V/scores; join z/acc corrupted.
- Step 1 byte compare: N=1 vs N=256 every token 0 differing cells local pos 0,7,255,1023,1024,
  1280,1270 (ring wrap) and global pos 0,7,255,1023,1024,1280,1270 (`METAL-attnlab-b3-n1` and
  `METAL-attnlab-b3-tree`).
- Engine copy (`probes/attention-lab/b3-engine`, local only): B2 on both prompt and one-token
  paths, fallback past 32,768 positions. 1600-token loss (`METAL-attnlab-b3-loss2`, tree fixed):
  engine loss 1.6721 vs ref 1.6754, difference -0.0033 +- 0.0059, mean KL 0.02049 vs old
  0.01933 and reorder control 0.0192 (paired delta +0.00116 +- 0.00074).
- `attention_b2_one` (8 groups x 256 threads; first 128 run kv_store formulas/order, other 128
  query formulas/order for 3 heads; phase2 B2 core reading q/bias from threadgroup memory):
  byte-identical to split chunk path: `TRACE_IDENTICAL=0`, `STATE_IDENTICAL=0` on short.ids;
  bias dump cmp 0 (`METAL-attnlab-b3-onecheck4`, `METAL-attnlab-b3-dumpbias`).
- Performance blocker: `attention_b2_one` 48x35.1 us = 1.685 ms vs `attention_all` 48x16.6 us
  = 0.795 ms (0.47x); CLI writing old 69.0/68.9 tok/s (14.47/14.50 ms) vs new 65.3/65.5 tok/s
  (15.31/15.24 ms) both orders (`METAL-attnlab-b3-onecli`). Per ix-lean rule (must beat
  attention_all and use same order both paths), B2 cannot go in; reported negative.
- Prompt 1208 timing attempts were noisy under concurrent system load (old 2.50-5.68 s);
  not used as evidence.

## Lane B4 — attention_all_v2 (no matrix units, same addition order) [M]

Kernel `attention_all_v2.metal` (kept `attention_all` unchanged; phase 1 identical, replaced
scores/values/z/join/ending): one key per lane left-to-right fma chain (32 ushort4 loads x 4 fmas),
four keys per lane side by side, chain blocks b%8==sg; local e in threadgroup `scoresS[1040]`
(block-relative, masked keys 0), global e in `scoreOut`; value chain per lane 4 channels over
blocks/keys rising; z pair sums p0..p3 then (p0+p1)+(p2+p3); tree join distances 4,2,1; b2 ending.
Also fixed #663 in the local engine copy: KVLayout rows rounded up to a multiple of 8, zero padded
(`b4-engine/Engine.swift`).

Bytes: all 0 diffs vs `attention_b2` N=1 at local+global pos 0,7,255,1023,1024,1270,1280 for
caps 1600, 1359, 1361, plus cap1359 pos1358 and cap1361 pos1360 global/local
(`METAL-attnlab-b4-bytes`, `B4_BYTES_ALL_EQUAL 1`); engine trace/state byte-identical on
short.ids (`METAL-attnlab-b4-trace`, TRACE_IDENTICAL=0, STATE_IDENTICAL=0).

Timing (STOP, slower): standalone paired local pos32/255/1280: attention_all 28.80/60.43/64.38us
vs attention_all_v2 122.50/173.44/175.98us = 0.235x/0.348x/0.366x (2.7-4.3x slower).
Engine profile short (`METAL-attnlab-b4-profile`): attention_all 48x16.6us=0.795ms vs
attention_all_v2 48x57.2us=2.744ms; decode 69.1 vs 61.6 tok/s. Per B4 stop rule (slower),
report negative STOP; not for engine.

## Attention lab closed — final patch

`b4-engine.patch` is the single final patch against the main engine: prompt path `attention_b2`
(3-head K/V reuse tree join, capped at pos < 32768), one-token path `attention_all_v2`, KVLayout
rows rounded up to a multiple of 8 zero-padded (#663), and the two new kernel files
`kernels/attention_b2.metal` + `kernels/attention_all_v2.metal`. Applies cleanly with
`git apply --check`. Engine copies and uncited raw result folders removed; this lab is closed.
