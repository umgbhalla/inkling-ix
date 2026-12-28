#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/row-lab/build/next
case "$2" in 0|9728) ;; *) echo 'usage: next.sh PROMPT 0|9728' >&2; exit 2 ;; esac
bash scripts/budget.sh
probes/harness/ixprobe "FL-wide-next-$2" --repeat 2 --timeout 300 --lease gpu,mem -- \
    env IX_EXACT=0 WIDE_SCALE_POS="$2" "$p/bench" "$MODEL" "$PWD/$p/ix.metallib" "$1"
