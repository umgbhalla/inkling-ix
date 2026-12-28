#!/bin/bash
# The GPU coordinator runs this once with the original far10k.ids prompt.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/row-lab/build
bash scripts/budget.sh
probes/harness/ixprobe FL-wide-warm --repeat 2 --timeout 240 --lease gpu,mem -- \
    env IX_EXACT=0 "$p/bench" "$MODEL" "$PWD/$p/ix.metallib" "$1"
