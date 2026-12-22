# A BF16 exponent window per row

This probe tries the storage idea in
[Megakernel Zoo's Mac run log](https://github.com/dangxingyu/megakernel-zoo/blob/95e315c808a7d935c10ef924a8fc0d901bfc3b89/runs-mac/fable-c-m5max-2/progress.md#L27-L37)
with the Base checkpoint and this engine's accumulation order. It differs
from the [block experiment](../blockgemv/FIXED.md). Here a lane knows its
format once per row, with no per-block descriptor or exception read.

## Format and checks

All sizes and offsets in this section are format or model constants [S].
Within a row, let `b` be the smallest BF16 exponent. If the difference
between largest and smallest exponent exceeds 15, keep the entire row raw.
Otherwise store the following 12-bit code. This preserves signed zeros,
subnormals, infinities and NaN payloads as storage bits.

~~~text
code = 2 * ((exponent - b) * 128 + mantissa) + sign
word = (code % 2) * 32768 + (code / 2) + b * 128
~~~

[Window.lean](Window.lean) proves the range, inverse, nibble packing, and
uniform format of each pair of rows. [The CPU packer](packing.h) places
16 words into 24 bytes. Of each 4 vectors, the last occupies the unused
top nibbles of the first 3. Put the compressed rows first, demoting one
if necessary so a group never takes both branches. Each row has an 8-byte
entry giving its original output index and exponent offset.

[The shader](window.metal) moves the sign with a 16-bit rotate, then adds
the bias. Lean checks that the masked rotate moves the sign to the specified
bit. The host permutation, actual Metal operations, bindings and offsets
still rely on the implementation checks. An independent
restore dispatch checks every input word against the original. The GEMV
test uses the actual [engine kernel](../../../engine/kernels/dense.metal)
for its reference. It keeps 16 chains, each accumulating 16-column blocks,
and the final ordered reduction from [common.h](../../../engine/kernels/common.h).

## Measurement

The [host](bench.mm) first restores every possible BF16 word, then tests
an odd number of eligible rows, both sides of the exponent cutoff, all-raw
storage and an order-sensitive sum. For each matrix, the same deterministic
BF16-valued input is used on all paths. Before timing, the raw FP32 and
BF16-rounded outputs must match the engine bitwise. Every timed output is
poisoned, then compared after completion. All checks stay outside inference.

| Path | Order | Storage |
|---|---|---|
| Engine | Checkpoint | Original BF16 |
| Mapped | Eligible rows first, scatter output | Original BF16 |
| Packed | Same as mapped | Window codes and raw fallback |

A pass visits each large BF16 layer matrix once, or scores the complete
padded output matrix once. These pools exceed cache capacity. There is no
forced cache flush. The dense pass omits loop repetitions, routing and
convolution. The full head bypasses the production shortlist. These
measurements are isolated controls.

Each process executes 2 [S] extra warm-up rounds and 12 [S] timed rounds.
Every permutation of the 3 [S] paths occurs twice. Reverse order flips
each permutation. GPU time uses command-buffer timestamps. Wall time runs
from commit through completion, excluding encoding, packing and checking.
Changes are the median of within-round percentages, so the ratio of the
separate medians can disagree in sign. Smaller time is better.

## Hyperion results

All values in the table come from clean ixprobe runs [M] on M4 Max,
macOS build 25F84 [M]. We repeated both dense orders in a quiet window
after concurrent work on this machine was reported. The earlier pair also
disagreed in sign. Here are the repeats and both head orders.
All restored words and GEMV outputs matched, including the cancellation
test. The last columns compare packed with the indicated control.

| Pool and order | Engine GPU us [M] | Mapped GPU us [M] | Packed GPU us [M] | GPU vs engine [M] | GPU vs mapped [M] | Wall vs engine [M] |
|---|---:|---:|---:|---:|---:|---:|
| [Dense forward](dense-forward.txt) | 6,296.88 [M] | 6,511.02 [M] | 6,336.38 [M] | +1.87% [M] | +0.15% [M] | +2.81% [M] |
| [Dense reverse](dense-reverse.txt) | 4,122.98 [M] | 4,130.56 [M] | 3,789.00 [M] | -5.63% [M] | -11.16% [M] | -5.91% [M] |
| [Head forward](head-forward.txt) | 1,881.27 [M] | 1,868.27 [M] | 1,451.94 [M] | -22.71% [M] | -21.95% [M] | -20.74% [M] |
| [Head reverse](head-reverse.txt) | 1,814.25 [M] | 1,821.62 [M] | 1,424.00 [M] | -21.50% [M] | -21.95% [M] | -19.67% [M] |

- Dense stored 210,906 of 261,120 rows [M] in the narrower format,
  reducing 1,288,175,616 to 1,031,440,896 bytes [M] including the map.
  The direction of the time change varied. Keep the existing layout.
- The full head stored 169,756 of 201,024 rows [M] in the narrower format,
  reducing 926,318,592 to 732,367,872 bytes [M]. Packed won all 24 paired
  rounds [M], including against the reordered raw control. This result is
  for full GEMV. The [engine](../../../engine/Engine.swift) normally screens
  a single head, and wide verification uses a tiled matrix kernel plus the
  vocabulary tail. Neither path is accelerated by this probe.

Run `python3 -B probes/weights/row-window/summary.py probes/weights/row-window/*.txt`
for the paired changes, full ranges and win counts. The summary rejects
dirty, incomplete and unbalanced logs.

## Reproduce

Set `MODEL` to the official Base safetensors file. Run from the root on
the target Mac, keeping the paired orders separate. Command constants
are [S]. Use the measurements only if the idle and overlap checks pass.

~~~bash
(
set -euo pipefail
d=probes/weights/row-window
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
(cd lean/spec && taskpolicy -b nice -n 19 "$HOME/.elan/bin/lean" -j 2 "../../$d/Window.lean")
"$d/build.sh" "$t"
python3 -B "$d/test_summary.py"
for pool in dense head; do
    for order in forward reverse; do
        tag="rows-$pool-$order-$$"
        probes/harness/ixprobe "$tag" --lease cpu,gpu,mem --repeat 1 --timeout 35 -- \
            taskpolicy -b nice -n 19 "$t/rows" "$t/rows.metallib" "$MODEL" "$pool" "$order"
        python3 -B "$d/summary.py" "probes/results/clean/$tag"
    done
done
)
~~~
