# Global one-token attention split into 4,096-position blocks

Isolated kernel and probe only; Engine.swift integration and the matching prompt kernel are left to
ix-lean. Files: `global_split.metal` (two kernels), `global_probe.swift` (verify/timing harness),
`build.sh` (also builds `probes/.bin/global.metallib` and `probes/.bin/global_probe`).

## Order (matches ix-lean #729)
- Block k holds positions `k*4096 .. (k+1)*4096-1`; `BLOCK_ROWS = 4096` (hardcoded in this isolated
  probe; move to `common.h` when integrated).
- One threadgroup per (KV head, block), 3 query heads share it, 256 threads = 8 chains.
- Inside a block chain c adds positions `j mod 8 = c` in rising order from zero.
- Block sum adds chains 0..7 from zero; the total starts with block 0 and adds blocks 1, 2, ... in order.
- The maximum is taken over all positions first (block maxima, then join max in block order).
- The current token is the last member of its chain, as in `attention_all`.
- Join kernel: one threadgroup per query head (24 groups x 32 lanes).

## Byte equality vs attention_all
`global_probe LIBRARY verify POS...` compares `out`, `qout`, `scoreOut`, full `K`/`V` caches, and
`khist`/`vhist` byte for byte. All PASS [M]:
0, 1, 7, 8, 15, 16, 31, 32, 127, 128, 255, 256, 511, 512, 1023, 1024, 1025, 2047, 2048, 4095, 4096.
Positions <= 4095 are single-block and match by construction. Position 4096 also matched in this
test (two blocks; newest was not the maximum for any head); beyond 4,096 the block join order is the
new order above, not the old `attention_all` chain order.

Evidence: `probes/results/clean/METAL-global-split-verify2/run-1.out`.

## Timing, one global visit [M]
Synthetic caches (K/V constant bf16 0.25, small inputs random); timing only, no accuracy claim.
`attention_all` 24 groups x 256 threads vs `split` block grid `8*blocks` x 256 + join 24 x 32.
Command buffer GPU time, median of 3, per call; unique K+V bytes = `8 * (pos+1) * 512`.

| Position | blocks | attention_all | split | speedup | 8 global visits |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 3 | 0.446 ms (75 GB/s) | 0.296 ms (113 GB/s) | 1.50x | 3.57 -> 2.37 ms (save 1.20 ms) |
| 32,768 | 9 | 1.818 ms (74 GB/s) | 0.394 ms (341 GB/s) | 4.61x | 14.55 -> 3.15 ms (save 11.39 ms) |
| 65,536 | 17 | 3.649 ms (74 GB/s) | 0.776 ms (346 GB/s) | 4.70x | 29.19 -> 6.21 ms (save 22.99 ms) |

Evidence: `probes/results/clean/METAL-global-split-time1/run-1.out`.

## Open
- Not wired into `Engine.swift` (needs scratch for `ptop`/`pz`/`pacc`, block count in args, and the
  join dispatch with a buffer barrier).
- Prompt kernel must write/read blocks in the same order; the proof and integration belong to ix-lean.
- `pos = 4096` matching is data-dependent; guaranteed identity is for positions < 4,096 (one block).
