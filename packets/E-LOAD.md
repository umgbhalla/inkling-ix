~~~text
id:         E-LOAD
track:      T-MODEL
module:     engine/Weights.swift
status:     built
owner:      ix-astra
depends:    none
produces:   Lower full-process startup latency for the mapped checkpoint
ladder:     L4 [S] engine. Keep the official weight bytes and arithmetic.
acceptance: Count all startup work. Verify greedy IDs and the prompt trace. No persistent cache.
branch:     pk/E-LOAD
~~~

## Change

Keep the official checkpoint open read-only, map it read-only with
MAP_SHARED and give Metal the same no-copy buffer. The checkpoint must
remain immutable while in use. A private mapping spent most of the extra
wall time waiting for the first command buffer. There is no change to
the weight format, math, command sequence or head table.

## Reproduction and results

Build 3bb3624 [S] with `engine/build.sh`, then build again with only
the mapping flag changed. Use the same verified head table, official
19,526,019,168-byte checkpoint [M] and t1 prompt of 26 tokens [M].
Run `ix generate MODEL t1.ids COUNT` through ixprobe, alternating which
binary goes first. Each row gives a pair of clean runs. Wall time covers
a fresh process through exit with a warm filesystem cache. Prompt time
starts after engine construction. Exclude pairs flagged for background
CPU use during backup, compilation or other work.

| Output IDs [M] | First run | Private wall s [M] | Shared wall s [M] | Private prompt s [M] | Shared prompt s [M] |
|---:|---|---:|---:|---:|---:|
| 1 | Private | 1.936 | 0.707 | 1.81 | 0.62 |
| 1 | Shared | 1.931 | 0.713 | 1.81 | 0.62 |
| 3 | Private | 1.971 | 0.749 | 1.81 | 0.62 |
| 3 | Shared | 1.963 | 0.736 | 1.81 | 0.61 |
| 128 | Private | 3.882 | 2.669 | 1.79 | 0.63 |

For the single output, median process time fell from 1.934 to 0.710 s
[M]. The longer run decoded at 65.8 and 65.5 tokens/s [M] respectively.
The gain is in startup. Cold storage reads were not measured.

All 128 greedy IDs [M] matched the saved baseline. Independent `ix trace`
runs matched byte for byte over 70,606,952 bytes [M], including all
visit fields, cached keys and values, final hidden states and picks.
Trace SHA-256 [M] `8efb8b93b3a52ce97fc978c32fa60ee1a1a9f04e9d697b557d6712be1c54eb7d`.
Checkpoint inode, size, modification time and mode were unchanged.
