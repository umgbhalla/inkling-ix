#!/bin/bash
# GPU coordinator only. No frozen routes. One new process per width and arm.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=$PWD/probes/flame/row-lab/build/thin
: "${MODEL:?set MODEL to the Instruct safetensors file}"
case ${1:-all} in all|quad-[48]|pair-[48]|both-[48]) ;; *) exit 2 ;; esac
base=plan,team3_24,down8
for tile in quad pair both; do
    case $tile in
        quad) change=lift4 ;;
        pair) change=lift2 ;;
        both) change=lift4,lift2 ;;
    esac
    for n in 4 8; do
        [[ ${1:-all} == all || ${1:-} == "$tile-$n" ]] || continue
        bash scripts/budget.sh
        probes/harness/ixprobe "FL-lift-$tile-$n" --repeat 2 --timeout 90 --lease gpu,mem -- \
            env IX_EXACT=0 CUT_READ=256 CUT_ON="$base" IX_LIB="$p/ix.metallib" \
            "$p/cut" "$MODEL" "$p/ids$n" "$n" pair 8 0 1 "$base,$change"
    done
done
