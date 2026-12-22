#!/bin/bash
# Construct a non-template reference with the same arithmetic as the
# engine under test. The caller supplies a fresh scratch directory.
set -euo pipefail
engine=${1:?pass the engine source directory}
out=${2:?pass the output directory}
old=8bee8341081ab60a396c910dbe3061c6425d3547
grid=87faa94f22f2dde48c13cbae40f58d981df338d1
fused=6c5ce9179ce97f4a6a22b98a825725cfecb4eeb6
mkdir "$out"
case $(git hash-object "$engine/kernels/common.h") in
    9c38dc225021b263813ecc36584c750e8d38097d)
        git archive "$old" engine/kernels/{attention.metal,common.h} | tar -x -C "$out" ;;
    b377551db706f97f859a73d441087a4fafda2685)
        # Back out precisely the old pitch edit on the approved fma tree.
        # Do not copy the tested kernel into its own reference.
        git archive "$fused" engine/kernels/{attention.metal,common.h} | tar -x -C "$out"
        git diff --no-ext-diff "$old" "$grid" -- engine/kernels/attention.metal |
            (cd "$out" && patch -s -R -f -F 0 -p1)
        test "$(git hash-object "$out/engine/kernels/attention.metal")" = 59e9b08a5c66011b9a0cd0d9c6baa4a06db96c3b ;;
    *) echo "Unreviewed shared Metal header. Check the arithmetic contract." >&2; exit 1 ;;
esac
cmp "$out/engine/kernels/common.h" "$engine/kernels/common.h"
