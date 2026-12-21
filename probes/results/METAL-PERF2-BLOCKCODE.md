# METAL-PERF2-BLOCKCODE — lossless bf16 block-code codec + GEMV probe (M4 Max) [M]

Date: 2026-12-22. Owner: ix-metal. Sources: `probes/metal-undoc/blockcode_gemv.metal`,
`probes/metal-undoc/blockcode_gemv_probe.swift`. Raw output: `probes/results/METAL-PERF2-blockcode.txt`
and clean ixprobe run `probes/results/clean/METAL-perf2-blockcode/run-1.{out,meta}` (clean=1,
wall 0.795 s, no kernel panic). All runtime via `probes/harness/ixprobe --lease gpu`.

## Layout (confirmed with ix-astra/ix-lean via trochia; matches `BlockCode.lean`)
- Blocks of 64 weights along K; groups of 65536 blocks; per group: u32 descriptor table then
  payloads (no pad); u64 group-base table separate.
- Descriptor LE u32: top bits[7:0], width w bits[11:8] (0..8), payload offset/8 bits[31:12]
  relative to group payload start. Payload = 64 sign+mantissa bytes then 8*w bytes of
  consecutive w-bit `(top - exponent)` fields, LSB-first.
- Kernel decoder reproduces the exact 16-bit bf16 word (§`decode_weight`).

## Correctness [M]
- **Exhaustive codec roundtrip**: 65,536 patterns = all bf16 words in 1024 blocks of 64
  (spans up to 255 → w=8; includes NaN payloads, ±0, subnormals) → **0 mismatches**
  (`packed_bytes=69632`, w distribution exercised; GPU `unpack_bf16` vs raw bits).
- **GEMV raw vs block-code**: same fixed f32 accumulation order (64 threads/row, lane partial
  sums over blocks, deterministic 64-element reduction) → **bitMism=0, maxAbsDiff=0** on all
  six shapes.
- Synthetic weight generator spans block exponents 1..15 (w 0..4); packed bytes/raw = 0.727
  matches real-weight ideal 11.7/16 = 0.731 [M], so byte counts are realistic.

## Measured GEMV (M=1, interleaved ABAB in same process, median of 5 rounds) [M]
| N | K | blocks | raw MB | code MB | raw µs | code µs | T_code/T_raw | raw GB/s | code GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2304 | 2304 | 82,944 | 10.6 | 7.71 | 42.2 | 96.0 | **2.275×** | 251.4 | 80.3 |
| 2304 | 3072 | 110,592 | 14.2 | 10.28 | 37.0 | 131.7 | **3.559×** | 382.6 | 78.1 |
| 3072 | 2304 | 110,592 | 14.2 | 10.28 | 34.2 | 124.7 | **3.648×** | 414.3 | 82.5 |
| 2304 | 1152 | 41,472 | 5.3 | 3.86 | 17.7 | 50.5 | **2.859×** | 300.7 | 76.4 |
| 1152 | 2304 | 41,472 | 5.3 | 3.86 | 18.9 | 54.2 | **2.869×** | 280.9 | 71.1 |
| 16384 | 2304 | 589,824 | 75.5 | 54.85 | 240.1 | 541.9 | **2.257×** | 314.4 | 101.2 |

## Verdict
- Codec is **lossless and GPU-decodable** (bit-exact), and reads 27.3% fewer bytes, but the
  straightforward one-weight-per-thread decode kernel is **2.26–3.65× slower** than raw bf16
  GEMV and saturates at ~71–101 GB/s effective code bandwidth (ALU/instruction-bound, not
  DRAM-bound). It **fails the pre-registered keep gate** (`T_code ≤ 0.85 T_raw`) and hits the
  kill gate (`≥ 1.00×`).
- Verdict: do **not** adopt this storage-only block code for GPU decode as-is; bytes are not
  the bottleneck once decode ALU is included. Any future attempt would need a much cheaper
  decode (e.g., hardware-friendly sub-byte format / fewer instructions per weight) and must
  re-run the same bitwise-gated A/B; for now the 3.50→2.56 GB/token ceiling remains
  unrealized in inference time on M4 Max.
