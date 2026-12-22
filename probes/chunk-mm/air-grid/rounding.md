# Explicit fused multiply-add, paired hardware check

At `a2fc44a` [S] some attention and residual expressions changed from
allowing contraction to explicitly requesting FMA. The
[compiled grid comparison](README.md) checks scheduling within each
version. This experiment checks behavior across versions.

## Setup

On Hyperion (M4 Max, macOS 25F84 [M]) we used the same host from
`cd40d38` [S] and the official Inkling Base weights and head table.
The two Swift executables were byte-identical. The old library came
from the original grid build at `35f0b0f` [S], identical engine sources
to `cd40d38` [S]. The other used `a2fc44a` [S].
The later checker edit at `06827c8` [S] changed no engine files.

The [paired step program](../steps.swift) used separate state per library
and alternated their order. After each pair it checked keys, values,
scratch, convolution history, generated IDs and token state. All compared
bytes matched. A step with every output requested checks the verifier.
Width one here uses supplied token IDs. It measures the cost of a single submitted step.

For verifier inputs, tokenize the README at `ce37c52` [S] with the Base
tokenizer, without special tokens. Take the first 32 and 112 IDs [S] for
the respective widths. The prompt case uses 781 tokens [S] with IDs
`(97 + 593*i) % 200058` [S], including a tail of 13 [M].
Warm up on the first 2 chunks [S]. Omit the final prompt tail from
timing. Run each library order separately with `ixprobe` and the CPU,
GPU and memory leases. An initial prompt run with competing CPU work
was excluded. See [clean samples and settings](rounding.txt).

## Results

Deltas are medians of within-pair changes in ms per submitted step,
new minus old. The rightmost columns reverse library order. A lower
number means less time. Wall and GPU intervals overlap.

| Input width [S] | Timed pairs per order [M] | GPU old first [M] | Wall old first [M] | GPU new first [M] | Wall new first [M] |
|---|---:|---:|---:|---:|---:|
| Single, 1 [S] | 30 [M] | -0.171 [M] | -0.349 [M] | -0.273 [M] | -0.645 [M] |
| Verify, 8 [S] | 12 [M] | +0.105 [M] | -0.332 [M] | -0.091 [M] | +0.263 [M] |
| Prompt, 128 [S] | 4 [M] | +0.122 [M] | -2.182 [M] | +0.468 [M] | +0.216 [M] |

The prompt GPU difference was at most 0.20% [E] of the original median.
The verification and prompt wall changes differed in sign between orders.
The reason to pin FMA is to remove a compiler choice about rounding.
These tests provide no general speedup or proof of equality for all inputs.
