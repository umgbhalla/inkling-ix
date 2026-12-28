#!/bin/bash
# Run by the GPU lease holder from the main checkout.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/prompt-cost/build
for exact in 1 0; do
    bash scripts/budget.sh
    probes/harness/ixprobe "FL-cost-exact$exact" --repeat 1 --timeout 240 --lease gpu,mem -- \
        env IX_EXACT="$exact" "$p/cost" "$MODEL" "$PWD/$p/ix.metallib" "$1"
done
