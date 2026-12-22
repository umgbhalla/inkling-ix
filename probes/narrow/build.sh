#!/bin/bash
# Materialize only in external scratch. One compiler at a time and two Swift jobs.
set -euo pipefail
: "$IX_RUN" "$IX_SCRATCH"
cd "$(dirname "$0")/../.."
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
test "$out" != "$PWD"
case "$out/" in "$PWD/"*|"$main/"*) exit 2;; esac
build() {
    test ! -d "$main/probes/.lease/gpu" || { echo "another GPU lease"; exit 3; }
    taskpolicy -b nice -n 19 "$@"
}
probes=probes/narrow
build python3 -B "$probes/make.py" "$out"
tables="$main/engine/build-instruct"
for name in head_table packed; do
    test -d "$tables/$name"
    if [ ! -e "$out/$name" ]; then ln -s "$tables/$name" "$out/$name"; fi
done
base=()
for f in engine/kernels/*.metal; do
    name=$(basename "$f" .metal)
    obj="$out/base-$name.air"
    build xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -c "$f" -o "$obj"
    base+=("$obj")
done
build xcrun metallib "${base[@]}" -o "$out/ix.metallib"
for cand in shuffle fold classes combined; do
    build xcrun metal -O2 -fno-fast-math -Wall -Wno-unused-variable -Iengine/kernels \
        -c "$out/$cand.metal" -o "$out/$cand.air"
    build xcrun metallib "$out/$cand.air" -o "$out/$cand.metallib"
done
build swiftc -O -j 2 engine/{Weights,Table,Draft}.swift "$out/"{ProbeEngine,CaptureDrafter}.swift \
    "$probes/"{Profile,Bench}.swift -o "$out/narrow"
shasum -a 256 "$out/narrow" "$out/"*.metallib
