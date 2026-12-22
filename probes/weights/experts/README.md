# Cold NVFP4 expert products

Capture the first token of "The" in the official CPU model. Intercept the
two linear operations per expert after their normal activation quantization.
The inputs, codes, scales, outer factors and routing come from the real forward
pass through 8 [S] successive distinct layers. Each dispatch performs one
projection for all 8 [S] selected experts. The test stops after collecting
those layers. No weights or activation dumps are committed.

This probe compares GPU and CPU words under a fixed sum order [M].
Equivalence to cspec and CUDA remains open. Apply refmath Q1 [S] with the reference's existing
scale rounding. Precompute a table of the scaled E4M3 values per expert.
Accumulate the products into 64 [S] scalar chains and sum the partials in
ascending order. Compare every pre-BF16 word against the independent NumPy
implementation. The wider kernel reads 8 [S] codes per lane and processes
4 [S] rows per group. The half-precision lookup stores only exact E2M1 values,
including signed zero. The host verifies every entry before use. Multiplication
and summation remain float32 [S] with contraction off.

## Run

Set MODEL to the official directory and PYTHON to the ref environment's
Python binary. Run from the packet root with the memory lease free. All
command constants are [S]. The transient files include model weights.

~~~sh
(
set -eu
root=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
dir=probes/weights/experts
taskpolicy -b nice -n 19 make -j 2 -C "$dir" OUT="$tmp"
VECLIB_MAXIMUM_THREADS=2 "$root/probes/harness/ixprobe" "capture-$$" --lease cpu,mem --repeat 1 -- \
    taskpolicy -b nice -n 19 "$PYTHON" "$dir/prepare.py" "$MODEL" "$tmp/data"
"$root/probes/harness/ixprobe" "expert-$$" --lease gpu,mem --repeat 1 -- \
    "$tmp/expert" "$tmp/expert.metallib" "$tmp/data"
cat "$root/probes/results/clean/expert-$$/run-1."{meta,out}
)
~~~

## Measurement

Time complete sweeps through different matrices. Rotate the starting kernel
over 12 [S] timed rounds after 3 [S] correctness and warm-up rounds. Each
timed buffer holds 4 [S] sweeps. Divide by dispatch count. Throughput counts
only the packed weight and scale bytes. It excludes the auxiliary lookup
tables, inputs, outputs and capture time. The read-only kernel checksums the
same planes and verifies every page against CPU. It does no matrix arithmetic.

The wider kernel improved over the paired implementation. It did not reach
read-only throughput. These are projection measurements only. They exclude
routing, quantization, activation, combine and all other model work.

## Clean repeat

[Recorded measurements](clean.txt) on Mac16,6 [M], build 25F84 [M], normal
GPU scheduling via ixprobe. Load gate 4 [S]. The CPU checked all pair
table values including signed zero. Both paths matched all 294912 [M]
output words. The read-only checksums matched too. Use this run instead
of the earlier timing with competing CPU activity.

| Matrix | Packed bytes per visit [M] | Read GB/s [M] | Pair GB/s [M] | Wider GB/s [M] | Pair us [M] | Wider us [M] |
|---|---:|---:|---:|---:|---:|---:|
| W13 [S] | 23887872 | 502.82 | 281.59 | 392.27 | 84.83 | 60.90 |
| W2 [S] | 11943936 | 539.06 | 242.63 | 348.17 | 49.23 | 34.31 |
