# Verification head with prearranged weights

The [row-window GEMV](../row-window/README.md) saved time when scoring
the entire output matrix for a single token. A normal single token uses
the shortlist. The relevant question is whether full projection for a
group of guesses can use the same storage idea.

## Controls

At revision `cd40d38` [S], [fullHeads](../../../engine/Engine.swift)
sends the first 200,048 vocabulary rows [S] to the
[step matrix kernel](../../../engine/kernels/dense.metal) and the last
10 [S] to per-token GEMV. Each input width is within one sequence.
We use the same step dimensions, 512 threads [S], 16 chains [S],
ascending fold and original tail GEMV. The tested changes are limited
to the weight buffer and output row mapping in the complete tiles.

| Path | Weight layout | What the comparison isolates |
|---|---|---|
| Engine | Ordinary row-major BF16 | Original kernel |
| Linear | Original row order, BF16 grouped by lane | Lane layout and explicit fragment loads |
| Mapped | Same fragments, eligible rows first | Cost of the permutation and output scatter |
| Packed | Same row order as mapped, short codes then raw tiles | Net effect of fewer stored bytes and unpacking |

The [host](bench.mm) rearranges the weight pairs each Metal lane needs
together. The [kernel](step.metal) loads each pair directly into the
transposed matrix fragment. Whole tiles choose one format. The
[coordinate proof](Fragment.lean) relates each tile position to one
lane and one slot. It also checks the raw boundary and index width.
The [storage proof](../row-window/Window.lean) covers the individual
codes. Neither models Apple's fragment representation, the actual
packer or final machine instructions.

## Isolated measurements

The input contains the last 8 hidden rows [M] of the official Base
[short prompt](../../../engine/tests/data/short.ids). The float stride
is 424,064 [S], matching a scratch arena with capacity 1,359 [S].
There are 168,928 encoded rows [M]. Including the uncompressed tail
and row map, packed storage is 728,862,592 bytes [M] versus
921,867,264 bytes [M] for raw weights. Preparation is outside timing.
We compare every logit and greedy ID and check all poisoned padding
after completion. No mismatches occurred.

The [forward](forward.txt) and [reverse](reverse.txt) trials on Hyperion
use the ordinary process priority. Both passed the shared lease and
contamination checks. Each width has 4 [S] warm-up and 12 [S] measured
rounds per process. Every path occurs equally often in each slot, and
each possible ordered pair of different neighbors within a round occurs equally often.
The second process reverses width and execution order. Values are
medians of paired changes, packed versus engine. Negative is faster.

| Rows [S] | GPU forward [M] | GPU reverse [M] | Commit through completion forward [M] | Reverse [M] |
|---|---:|---:|---:|---:|
| 4 [S] | -30.17% [M] | -24.71% [M] | -27.99% [M] | -21.59% [M] |
| 8 [S] | -23.44% [M] | -29.84% [M] | -19.40% [M] | -22.10% [M] |

The spread matters. At width 4 [S] the reverse run included a packed
GPU time 132.09% higher than its paired baseline [M]. The raw controls
also show a substantial effect from changing layout alone. The preliminary
low-priority runs even favored mapped raw over packed. No GPU frequency
or counter attribution is inferred from these timestamps.

## Whole verification steps

The [private host](prepare.py) replaces only the complete vocabulary
tiles in a temporary copy of the pinned engine. The [step test](../../chunk-mm/steps.swift)
uses separate states. The two libraries take turns going first. A second
process reverses their starting order. The inputs are the first 56 or
112 IDs [S] of the [same prompt](../../../engine/tests/data/prompt.ids).
These are short, forced token streams. No drafter runs.

All 14 steps [M] per process matched after completion, including
keys, values, history, scratch, generated IDs and current token. The
test also counted 14 prepared projections [M] per candidate and none
in the control. The initial adapter placed the map in the argument slot.
The state comparison caught that error immediately. All results below
use the corrected bindings.

The [saved samples](steps) exclude the first 2 steps [S] per process.
Each cell gives the median paired change in milliseconds for the
original library first and then the prepared one first. The
[summary](step_summary.py) recomputes medians from samples rounded to
0.001 ms [S]. Wall time includes encoding, submission and the wait.
It excludes setup, comparisons and loading the checkpoint.

| Width | Variant | GPU ms per step | Wall ms per step | Faster on wall |
|---|---|---:|---:|---:|
| 4 [S] | Linear | -0.226, +0.062 [M] | -0.031, +0.282 [M] | 11/24 [M] |
| 4 [S] | Packed | -0.349, -0.682 [M] | -0.532, -1.009 [M] | 15/24 [M] |
| 8 [S] | Linear | -0.016, -0.010 [M] | -0.550, -0.295 [M] | 15/24 [M] |
| 8 [S] | Packed | -0.224, -0.310 [M] | -0.309, -0.467 [M] | 14/24 [M] |

Keep the change in the probe. The engine still needs the original rows
for the shortlist. The additional packed buffers use 728,816,512 bytes
[M] without the tail. Loading them took 67.1 to 67.8 ms [M] after
packing. A user who only needs a few guesses may never recover that
cost. The result leaves open whether packing helps live generation.

## Reproduce

Run from the root on the target Mac. Set `MODEL` to the official
Base safetensors file, `IX` to the CLI built at `cd40d38` [S], and
`IX_HEAD_TABLE` to the corresponding head table directory.
The scratch root must be empty. It will contain copies of weights.
Keep the order arms separate and inspect each metadata file for
contamination. Command parameters below are [S].

~~~bash
(
set -euo pipefail
d=probes/weights/head-window
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
export IX_HEAD_TABLE
(cd lean/spec && taskpolicy -b nice -n 19 "$HOME/.elan/bin/lean" -j 2 "../../$d/Fragment.lean")
"$d/build.sh" "$t"
"$d/steps.sh" "$t"
python3 -B "$d/test_summary.py"
mkdir "$t/results"
probe() {
    local id="hw-$$-$1"
    shift
    probes/harness/ixprobe "$id" --lease cpu,gpu,mem --repeat 1 --timeout 30 -- "$@"
    local f="probes/results/clean/$id/run-1"
    rg -q '^probe=.* clean=1 ' "$f.meta"
    cat "$f.meta" "$f.out" > "$t/results/$id.txt"
}
probe hidden "$IX" hidden "$MODEL" engine/tests/data/short.ids "$t/y"
probe forward "$t/head" "$t/head.metallib" "$MODEL" "$t/y" forward
probe reverse "$t/head" "$t/head.metallib" "$MODEL" "$t/y" reverse "$t/tables"
python3 -B "$d/summary.py" probes/results/clean/hw-$$-{forward,reverse}
for w in 4 8; do
    awk -v n=$((14*w)) '{for(i=1;i<=NF && n>0;i++,n--) print $i}' engine/tests/data/prompt.ids > "$t/input"
    for layout in linear packed; do
        a="$t/base/ix.metallib"
        b="$t/$layout/ix.metallib"
        probe "v$w-$layout-base-run" "$t/steps" "$MODEL" "$t/input" "$w" "$a" "$b"
        probe "v$w-$layout-new-run" "$t/steps" "$MODEL" "$t/input" "$w" "$b" "$a"
        for arm in base new; do
            name="v$w-$layout-$arm"
            mv "$t/results/hw-$$-$name-run.txt" "$t/results/$name.txt"
        done
    done
done
python3 -B "$d/step_summary.py" "$t/results"
)
~~~
