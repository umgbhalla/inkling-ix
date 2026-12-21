# Paired Metal decode probe

Compare the [raw and original packed kernels](../../metal-undoc/blockcode_gemv.metal)
with a paired decoder for the [same storage layout](../blockpack/README.md),
a paired raw baseline and the [fixed-width experiment](FIXED.md).
Use previously measured shape costs in [the baseline](../../results/METAL-PERF2-BLOCKCODE.md)
to identify the bottleneck. Each variable-width block used dependent loads
for the group, descriptor and per-lane bytes.

The new kernel resolves the group once per span, reads a pair of adjacent
weights per thread and unrolls across independent descriptors. It reads just
inside the end of the delta pair, so a partial field can borrow the preceding
raw halfword without crossing into the next block. At zero width the mask is zero.
The paired accumulators represent consecutive original lanes. Each sees the
same products in the same order. The final sum still runs from lane 0 to 63 [S].
This is an L1 [S] storage experiment against a fixed probe order. It does not
establish equivalence to a future engine or to CUDA.

## Reproduce on the target Mac

From the packet root, set MODEL to the official Base safetensors path.
All command constants and compiler options are [S].

~~~sh
(
set -eu
root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
taskpolicy -b nice -n 19 make -j 2 -C probes/weights/blockgemv OUT="$tmp"
"$root/probes/harness/ixprobe" "gemv-$$" --repeat 1 --lease gpu -- \
    taskpolicy -b nice -n 19 "$tmp/bench" "$tmp/gemv.metallib" "$MODEL" full
cat "$root/probes/results/clean/gemv-$$/run-1."{meta,out}
)
~~~

Omit `full` for a 16384-row [S] head slice. Use the CPU packer on real
matrices from layer 10 [S] and the unembedding tensor. Generated matrices
cover additional shapes only. The codec check includes every width from
0 through 8 [S], every BF16 bit pattern, and the largest group-relative offset.
The cancellation test compares the scalar CPU implementation to all GPU
paths. Fail on command errors or any differing output bit.

The first dispatch of each path is recorded separately. Following that,
rotate the starting path over 15 [S] rounds in full mode. The initial
variable-width experiment below used 9 [S] rounds before the extra paths
were added. Each batch encodes the same
number of dispatches per path and checks the result before reuse. GPU times
come from command-buffer timestamps. Wall times include commit through
completion. Both are divided by dispatch count. The packed size includes the
group table, descriptors and payload. The source shape supplies the raw size.

## How to read the timings

For an estimate of the [entropy study](../../results/WEIGHT-ENTROPY.md)
workload, multiply a representative shape's warm GPU median by its number
of visits. The two query-shaped weights are the query and attention gate.
Key and value share a shape. The output projection and relative projection
each occur once per visit. This is a shape-based estimate, not a measured
forward pass. It excludes expert matrices, cache traffic and all other ops.

| Representative | Visits [S] |
|---|---:|
| Query and attention gate | 96 |
| Output | 48 |
| Key and value | 96 |
| Relative | 48 |
| Full padded head | 1 |

Use the [original adoption gate](../../results/PERF2-IXLEAN-KERNELS.md).
A faster packed path can still lose to raw. The time ratio target is at most
0.85 [S] on dense and large workloads. A weighted ratio of at least 1 [S]
rules it out. All paths use safe Metal math with contraction off.

## Exploratory variable-width result

Mac16,6 [M], build 25F84 [M], Apple Metal 32023.883 [M]. Both full runs
recorded competing CPU activity, so these are provisional paired observations.
The run logs include the times and harness contamination flags. Each GPU run
decoded 4260416 [M] words with zero mismatches [M]. All matrix products matched
raw bits. Times are warm GPU medians in microseconds [M] for the earlier and
later run, in that order.

| Case | Raw [M] | Original packed [M] | Paired decoder [M] |
|---|---:|---:|---:|
| Query | 21.69 / 21.22 | 82.17 / 81.17 | 29.43 / 27.71 |
| Output | 25.56 / 24.75 | 99.30 / 89.63 | 31.16 / 29.19 |
| Key | 11.20 / 10.03 | 40.17 / 35.84 | 14.37 / 12.79 |
| Relative | 9.68 / 8.23 | 23.28 / 20.21 | 9.01 / 7.84 |
| Full head | 1976.00 / 2600.87 | 4168.87 / 6764.25 | 1654.25 / 2448.62 |

The weighted time ratio to raw was 1.141 / 1.129 [E]. The decoder improved
over the original packed implementation across these shapes. Keep raw as
the default. The full head alone is insufficient evidence for adoption.
