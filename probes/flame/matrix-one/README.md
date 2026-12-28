# Single-token attention with the B2 reduction order

This is a lane B lab. The reference for equality is
`probes/attention-lab/b2.metal`. Its arithmetic differs from main. Shipping
any version requires a quality comparison and user approval.

## Method

The probe uses the engine at `02bef7b` [S]. The build takes the convolution,
query and relative-bias source directly from `attention_one`. A group of
1024 threads serves each query head [S]. Each thread scores one row at a
time. It runs 128 ascending FP32 FMAs [S] to reproduce the matrix dot, with
no SIMD sum. As in B2, each valid score uses plain exp. The buffer covers
4104 positions [S], including the last tile of the largest proof input.
This design has no range claim for longer inputs.

Each value chain owns aligned 8-key tiles by absolute tile index modulo
8 [S]. Each column accumulates values in increasing position order. The
normalizer adds adjacent pairs before each chain update. Shuffles at
distances 1 and 2 reproduce B2's distances 1 and 8 with the four pairs
placed next to each other [S]. Both reductions join the chains at
distances 4, 2 and 1 [S]. Masked scores are zero. The final key and value
come from the group's convolved inputs, so a query head never waits for
another group to write the new row.

The byte test prepares an 8-token B2 batch and runs each token singly,
with both the fused gate and a separate gate [S]. Each incoming token
replaces a different finite sentinel in the sequential cache. The test
compares the complete attention and query vectors, updated keys and
values, and convolution history. It checks every token at starts 25,
1023, 1167, 1279, 1280, 4095 and 4096 [S]. No scratch score buffer is
compared. B2 leaves it unwritten.

## Timing

The lab alternates 8 pairs in each order after warmup [S]. It scales
command-buffer time from a slice of 5 local and 1 global visit to 48
visits [S]. The inputs are bounded synthetic data. Each pair owns
separate caches. This measures attention only.

- For one token both kernels include KV, query and bias. They output
  ungated vectors for the packed projection. Main uses 256 threads at
  position 25 and 1024 at 1167 [S]. The gate projection and the output
  projection are excluded from both arms. Reject if either order is
  slower by more than 0.10 ms at either position [S].
- For 8 and 256 tokens the first position is 1160 [S]. Both start with
  identical queries, bias and caches. Both include history saves. The
  stock arm uses the padded grid at 8 tokens and the compact grid at 256
  [S]. The prompt test reuses the local input and output slots after
  each barrier, with a distinct KV cache per visit. Changed-word counts
  therefore cover the final local and global prompt outputs.
- Positive savings favor the candidate. Timed outputs are allowed to
  differ from main. Every value must be finite, and both arms must leave
  identical KV and history.

## Reproduce

Build from the repository root [S].

```sh
bash probes/flame/matrix-one/build.sh
```

The GPU coordinator runs the proof first. Require a successful exit and
`B2_MATCH` before the two timing probes [S].

```sh
p=probes/flame/matrix-one/build/matrix
probes/harness/ixprobe FL-matrix-one-proof --repeat 1 --timeout 60 --lease gpu,mem -- "$p" proof
probes/harness/ixprobe FL-matrix-one-short --repeat 2 --timeout 60 --lease gpu,mem -- "$p" short
probes/harness/ixprobe FL-matrix-one-prompt --repeat 2 --timeout 60 --lease gpu,mem -- "$p" prompt
```

## Decision

**Reject this one-token kernel.** Both orders missed the allowed loss at
both positions. Width identity passed. All 112 single-token replays [M]
in `FL-matrix-one-proof` matched the B2 batch on the compared bytes.
This test used synthetic finite inputs and does not measure model loss.

All timing receipts in `FL-matrix-one-short` and `FL-matrix-one-prompt`
were clean [M]. Times are milliseconds per model visit mix [M].

| Width [S] | Position [S] | Run [M] | Main [M] | Candidate [M] | AB saved [M] | BA saved [M] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25 | 1 | 1.181 | 1.457 | -0.273 | -0.277 |
| 1 | 25 | 2 | 1.406 | 1.673 | -0.268 | -0.295 |
| 1 | 1167 | 1 | 1.490 | 2.354 | -0.676 | -0.625 |
| 1 | 1167 | 2 | 1.570 | 2.297 | -0.747 | -0.685 |
| 8 | 1160 | 1 | 4.129 | 2.223 | 1.887 | 1.937 |
| 8 | 1160 | 2 | 4.165 | 2.175 | 1.957 | 2.006 |
| 256 | 1160 | 1 | 80.262 | 18.510 | 61.746 | 61.793 |
| 256 | 1160 | 2 | 80.342 | 18.509 | 61.832 | 61.830 |

The scalar score chain has 128 dependent FMAs [S]. Adjacent scoring
lanes read keys 2048 bytes apart [S]. The new kernel also uses 26224
bytes of shared memory versus 14032 for the stock wide version [M].
These are possible costs. This test did not isolate them.

## Follow-up with matrix scores

The `scalar` and `mma` variants both use matrix multiply-accumulate for
the scores. Each SIMD group handles complete 8-key tiles, and only the
first product row writes the probabilities [S]. The tile containing the
latest token is assembled in shared memory. It holds the convolved current
row, older rows from the cache and zeroes beyond the current position.
This avoids any cross-group dependency on the latest cache write.

For fewer than 128 visible rows the group has 256 threads and space for
128 probabilities [S]. Otherwise it has 1024 threads, with room for
1032 local or 4104 global probabilities [S]. The local allocation covers
a window starting partway through a tile.

The `scalar` version assigns one or four output dimensions to each lane.
The `mma` version assigns one or four SIMD groups per chain. Each group
covers all or one quarter of a head's value columns. Each variant keeps
the same absolute chain assignment and reduction order. The byte check
adds start position 0 [S] to the earlier cases.

The limit stays at 0.10 ms [S] of additional time per token at either
position, in either order of either clean run. Build with the same script
and run the following through the GPU coordinator [S].

```sh
p=probes/flame/matrix-one/build/matrix
for v in scalar mma; do
  probes/harness/ixprobe FL-mteam-$v-proof --repeat 1 --timeout 60 --lease gpu,mem -- "$p" proof "$v" || break
  rg -q B2_MATCH "probes/results/clean/FL-mteam-$v-proof/run-1.out" || break
  probes/harness/ixprobe FL-mteam-$v-short --repeat 2 --timeout 60 --lease gpu,mem -- "$p" short "$v" || break
done
```

Both variants matched all 128 B2 token replays each [M]. Both failed
the latency limit. Every timing receipt was clean. The second long run
also had a slower control for each variant. The first run alone exceeds
the allowed loss in both orders for both variants.

| Values | Position [S] | Run [M] | Main ms [M] | Candidate ms [M] | AB saved ms [M] | BA saved ms [M] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar | 25 | 1 | 1.394 | 1.963 | -0.571 | -0.574 |
| Scalar | 25 | 2 | 1.361 | 1.959 | -0.580 | -0.590 |
| Scalar | 1167 | 1 | 1.579 | 2.105 | -0.613 | -0.502 |
| Scalar | 1167 | 2 | 2.289 | 3.282 | -1.021 | -0.922 |
| Matrix | 25 | 1 | 1.257 | 2.180 | -0.885 | -0.876 |
| Matrix | 25 | 2 | 1.343 | 2.295 | -0.968 | -0.926 |
| Matrix | 1167 | 1 | 1.480 | 2.287 | -0.786 | -0.773 |
| Matrix | 1167 | 2 | 2.230 | 3.493 | -1.252 | -1.217 |

Close the one-token experiment. Applying this arithmetic only to prompt
chunks could make the output depend on where a prompt is split.
