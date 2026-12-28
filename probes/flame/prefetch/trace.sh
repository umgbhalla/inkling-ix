#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/prefetch
out=$1
model=$2
if [ ! -x "$p/build/observe" ]; then bash "$p/build.sh"; fi
python3 "$p/inputs.py" "$out"
texts=("$out"/*.ids)
test "${#texts[@]}" -eq 24
for ids in "${texts[@]}"; do
    name=$(basename "$ids" .ids)
    test ! -f "$out/$name.bin" || continue
    bash scripts/budget.sh
    probes/harness/ixprobe "FL-predict-$name" --repeat 1 --timeout 60 --lease gpu,mem -- \
        "$p/build/observe" "$model" engine/build-instruct/ix.metallib "$ids" "$out/$name.bin"
done
