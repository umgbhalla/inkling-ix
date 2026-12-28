#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=build/matrix
stock=../../../engine/build-instruct
kernels=../../../engine/kernels
mkdir -p "$out"
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
(cd ../matrix-one && python3 compose.py "$tmp/attention.metal")
for f in "$tmp/attention.metal" ../../attention-lab/b2.metal; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$kernels" -c "$f" -o "$tmp/$(basename "$f" .metal).air"
done
for air in "$stock"/*.air; do
    case "$(basename "$air")" in
        attention.air|attention_b2.air) continue ;;
    esac
    cp "$air" "$tmp/"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$out/ix.metallib"
for f in head_table packed lanes; do
    ln -sfn "../../$stock/$f" "$out/$f"
    test -e "$out/$f"
done
CUT_OUT="$out" bash build.sh
