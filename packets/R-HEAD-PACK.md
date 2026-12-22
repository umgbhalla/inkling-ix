~~~text
id:         R-HEAD-PACK
track:      T-REF
module:     ref/ixref/head_screen.py
status:     built
owner:      ix-astra
depends:    R-HEAD-MEM
produces:   Write a group of signed output codes as contiguous little-endian bytes
ladder:     L4 [S] same quantized codes, outward bounds, metadata and physical layout.
acceptance: Verify all code positions and every packed file against the earlier builder. Preserve custom widths and bit counts. Measure preparation time and peak memory.
branch:     pk/R-HEAD-PACK
~~~

## Layout

A Metal lane reads 8 adjacent signed codes in 5 bytes [S]. Pack each
group with byte shifts in the same order. This writes each output byte
once. Keep the previous mask, padding and byte boundaries for nondefault
parameters. The scales, reconstruction and outward error calculation stay
unchanged.

## Checks

- Compared every file with the previously verified table for the full
  checkpoint. All 317692554 bytes across 200058 rows [M] matched,
  including scales, row errors and metadata. A concurrent build makes
  the full run unsuitable for timing.
- The scalar test covers every signed 5-bit value at each of the 32
  positions [S], reversed input, smaller blocks and the existing
  experimental 4-bit [S] layout. On real weights the old and new
  builders also matched on 28 files [M] from 7 parameter combinations
  [M] with a partial final chunk. All reference tests and the engine
  loss test passed.

## Preparation time

Build 8193 rows with a chunk of 4096 [S]. Time the builder alone in
fresh processes and check files after the timer stops. Alternate the
order on each pair. The medians are over 4 pairs [M] on AC power.
Raw measurements are in `probes/results/clean/ixperf-hp-pack-abba`.

| Builder | Elapsed ms [M] | Peak process MB [M] |
|---|---:|---:|
| Original at da9f90d [S] | 799.436 | 268.239 |
| Grouped packing | 676.627 | 266.887 |

This measures table preparation. The GPU reads the same table.
