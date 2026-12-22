# Lossless BF16 storage probe

This CPU experiment implements [IxSpec.BlockCode](../../../lean/spec/IxSpec/BlockCode.lean).
Lean proves the scalar identity and code width [S]. Tests check the C
implementation and its binary layout [M].
No model arithmetic changes. Storage savings alone do not establish faster inference.

## Reproduce

From the packet root on macOS, with the checkpoint path in `MODEL`, use the
shared checkout for the CPU and memory leases. Use Python with NumPy.
Run both test directories explicitly. The parent suite omits the codec. The commands use the build limits from
AGENTS.md [S]. Set `MODEL` to the safetensors file, not its directory.

~~~sh
(
set -eu
root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
dir=probes/weights/blockpack
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export IX_BLOCKPACK_LIB="$tmp/blockpack.dylib" PYTHONDONTWRITEBYTECODE=1
taskpolicy -b nice -n 19 make -j 2 -C "$dir" OUT="$tmp"
taskpolicy -b nice -n 19 python3 -m unittest discover -s probes/weights
taskpolicy -b nice -n 19 python3 -m unittest discover -s "$dir"
"$root/probes/harness/ixprobe" "blockpack-$$" --repeat 1 --lease cpu,mem -- \
    taskpolicy -b nice -n 19 python3 "$dir/verify.py" "$MODEL"
cat "$root/probes/results/clean/blockpack-$$/run-1."{meta,out}
)
~~~

By default the verifier retains a single encoded tensor in memory. Add
`--output NEW_DIRECTORY` to the verifier to keep a blob per tensor. Names and
shapes come from the original checkpoint. No copy of its metadata is needed
in the blobs. File system overhead is excluded.

## Layout

All format constants below are [S]. Integers are unsigned and little endian.
Only complete blocks of 64 words are accepted. No float conversions or padding.

~~~text
tensor
  u64 raw byte count
  u64 byte offset per group from start of tensor blob
  groups in input order, up to 65536 blocks each
    u32 descriptor per block
    block payloads in input order
      64 bytes, sign in bit 7 and mantissa in bits 0..6
      8 * width bytes of consecutive width-bit exponent deltas, LSB first
~~~

| Descriptor bits [S] | Field |
|---|---|
| 0..7 | Maximum exponent in the block |
| 8..11 | Bit length of maximum minus minimum exponent, including zero |
| 12..31 | Offset from group payload start, in units of 8 bytes |

For every word, the delta is the maximum exponent minus the word exponent.
This is nonnegative and fits the stated width. A block uses at most 16 [S]
offset units. The last possible start is 65535 * 16 = 1048560 [S], below
the 20-bit [S] limit. The next group starts a fresh offset space.

The independent test builds descriptors and a single integer bitstream
directly from the equations for every width. Other cases cover all 65536 [S]
words, a maximal group followed by another block, bad offsets, invalid widths,
delta underflow, truncation, trailing data and length accounting.

## Official Base checkpoint

All counts in the table are [M] bytes except the tensor column. The final
rows count repeated visits, with the input embedding excluded. They describe
a sum of encoded tensor sizes, not observed device traffic. The last row
uses the [entropy study](../../results/WEIGHT-ENTROPY.md) filter of at least
1000000 [S] bytes. Its original estimate omits random-access offsets.

| Scope | Tensors or visits | Raw | Size and group table | Descriptors | Payload | Total |
|---|---:|---:|---:|---:|---:|---:|
| All BF16 | 994 | 3854435328 | 18280 | 120451104 | 2778291520 | 2898760904 |
| Text BF16 | 572 | 3217923072 | 11488 | 100560096 | 2318121968 | 2418693552 |
| Text visits | 1283 | 3713504256 | 22560 | 116047008 | 2674214600 | 2790284168 |
| Entropy study visits | 289 | 3502669824 | 6656 | 109458432 | 2522136288 | 2631601376 |

The CPU verifier compared every decoded byte to the corresponding file range.
There were zero mismatches [M]. The full BF16 storage reduction was 24.79% [M].
The checkpoint also contains other dtypes, which are outside this comparison.
The ixprobe CPU run used a load gate of 8 [S] and recorded competing CPU
activity. Its timing is excluded. See the [separate GPU experiment](../../results/METAL-PERF2-BLOCKCODE.md)
for the cost of decoding during a matrix-vector product.
