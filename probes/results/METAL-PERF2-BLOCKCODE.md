# METAL-PERF2-BLOCKCODE — lossless bf16 block-code codec + GEMV probe (M4 Max) [M]

Date: 2026-12-22. Owner: ix-metal. Sources: `probes/metal-undoc/blockcode_gemv.metal`,
`probes/metal-undoc/blockcode_gemv_probe.swift`. Raw output: `probes/results/METAL-PERF2-blockcode.txt`;
clean ixprobe run `probes/results/clean/METAL-perf2-blockcode/run-1.{out,meta}` (clean=1, wall 0.802 s,
no kernel panic). All runtime via `probes/harness/ixprobe --lease gpu`.

## Layout (confirmed with ix-astra/ix-lean via trochia; matches `BlockCode.lean`)
- Blocks of 64 weights along K; groups of 65536 blocks; per group: u32 descriptor table then
  payloads (no pad); u64 group-base table separate.
- Descriptor LE u32: top bits[7:0], width w bits[11:8] (0..8), payload offset/8 bits[31:12]
  relative to group payload start. Payload = 64 sign+mantissa bytes then 8*w bytes of
  consecutive w-bit `(top - exponent)` fields, LSB-first.
- Kernel decoder reproduces the exact 16-bit bf16 word (`decode_weight`).

## Correctness [M]
- **All bf16 patterns (sequential)**: 65,536 words in 1024 blocks of 64 → **0 mismatches**
  (`packed_bytes=69632=1024*68`). Correction (ix-astra): sequential values keep one exponent per
  aligned 64-block, so this exercises **w=0 only** across all sign/mantissa/exponent/NaN patterns.
- **Explicit width 0..8 mixed-span vectors**: 144 blocks (16 per width) with deltas spanning
  `0..2^w-1`, crafted sign/mantissa → **0 mismatches**, `packed_bytes=14400` (covers w=1..8 decode
  including w=8 expansion blocks).
- **GEMV raw vs block-code**: same fixed f32 accumulation order (64 threads/row, lane partial
  sums over blocks, deterministic 64-element reduction) → **bitMism=0, maxAbsDiff=0** on all six
  shapes. Synthetic generator uses block spans 1..15 (w 0..4); packed/raw bytes = 0.727 matches
  real-weight ideal 11.7/16 = 0.731 [M].

## Measured GEMV (M=1, interleaved ABAB same process, median of 5 rounds) [M]
| N | K | blocks | raw MB | code MB | raw µs | code µs | T_code/T_raw | raw GB/s | code GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2304 | 2304 | 82,944 | 10.6 | 7.71 | 33.6 | 99.7 | **2.967×** | 316.0 | 77.4 |
| 2304 | 3072 | 110,592 | 14.2 | 10.28 | 27.5 | 79.7 | **2.898×** | 514.8 | 129.0 |
| 3072 | 2304 | 110,592 | 14.2 | 10.28 | 29.2 | 81.4 | **2.791×** | 485.3 | 126.4 |
| 2304 | 1152 | 41,472 | 5.3 | 3.86 | 13.9 | 34.7 | **2.505×** | 382.8 | 111.0 |
| 1152 | 2304 | 41,472 | 5.3 | 3.86 | 12.6 | 35.9 | **2.842×** | 420.2 | 107.4 |
| 16384 | 2304 | 589,824 | 75.5 | 54.85 | 185.0 | 374.1 | **2.022×** | 408.1 | 146.6 |

Across three independent runs (load varied) `T_code/T_raw` was 2.02–3.65×; every shape/run fails
the keep gate and hits the kill gate.

## Verdict
- Codec is **lossless and GPU-decodable** (bit-exact for w=0..8 and all shapes), and reads 27.3%
  fewer bytes, but the straightforward one-weight-per-thread decode kernel is **2.0–3.6× slower**
  than raw bf16 GEMV (effective code bandwidth ~77–147 GB/s vs raw 316–515 GB/s): ALU/instruction
  bound, not DRAM bound.
- It **fails the pre-registered keep gate** (`T_code ≤ 0.85 T_raw`) and hits the kill gate
  (`≥ 1.00×`). Verdict: do **not** adopt this storage-only block code for GPU decode as-is; bytes
  are not the bottleneck once decode ALU is counted. Any future attempt needs a much cheaper
  decode (ix-astra is taking fast-decode follow-up `P-BLOCK-GEMV` with same reduction/format);
  re-run the same bitwise-gated A/B. For now the 3.50→2.56 GB/token ceiling remains unrealized in
  inference time on M4 Max.
