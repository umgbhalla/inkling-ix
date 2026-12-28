#!/bin/bash
# Run by the GPU lease holder only.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/expert-mma/build
v=$1
n=$2
case "$v" in nva|nvb|mxa|mxb|nva,mxa|nvb,mxb) ;; *) exit 2 ;; esac
case "$n" in 1) reps=10 ;; 4|8) reps=4 ;; *) exit 2 ;; esac
base=plan,team3_24,down8
bash scripts/budget.sh
probes/harness/ixprobe "FL-ema-${v/,/-}-$n" --repeat 2 --timeout 90 --lease gpu,mem -- \
    env CUT_READ=57 CUT_ON="$base" IX_LIB="$PWD/$p/ix.metallib" \
    "$p/cut" "$MODEL" "$p/ids$n" "$n" arithmetic "$reps" 0 1 "$base,$v"
