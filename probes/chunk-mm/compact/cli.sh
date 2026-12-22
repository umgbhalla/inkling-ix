#!/bin/bash
# Compare two ready-to-run engine directories through the normal CLI.
# Supply a unique result label. Each invocation gets a fresh CPU process.
set -euo pipefail
cd "$(dirname "$0")/../../.."
prefix=${1:?pass a fresh label}
base=${2:?pass the baseline engine directory}
next=${3:?pass the candidate engine directory}
model=${4:?pass the checkpoint FILE}
ids=${5:?pass a token ID file}
for path in "$base" "$next"; do
    test -x "$path/ix" && test -s "$path/ix.metallib"
done
if [[ -e "probes/results/clean/$prefix-ab" || -e "probes/results/clean/$prefix-ba" ]]; then
    echo "Use a fresh result label" >&2
    exit 2
fi
# Each pair runs serially under one GPU lease. Compare the generated
# tokens only when both processes have exited. No comparison in a timed run.
pair() {
    probes/harness/ixprobe "$prefix-$1" --lease gpu,mem --repeat 1 --timeout 60 --max-wait 120 -- \
        bash -eu -c '
            for slot in 1 2; do
                echo "Engine $slot [S]"
                "${!slot}/ix" generate "$3" "$4" 8 > "$IX_SCRATCH/$slot.ids"
            done
            test "$(wc -w < "$IX_SCRATCH/1.ids")" -eq 8
            cmp "$IX_SCRATCH/1.ids" "$IX_SCRATCH/2.ids"
            echo "Tokens matched [M]"
        ' _ "$2" "$3" "$model" "$ids"
    cat "probes/results/clean/$prefix-$1/run-1.out"
    head -1 "probes/results/clean/$prefix-$1/run-1.meta"
}
pair ab "$base" "$next"
pair ba "$next" "$base"
