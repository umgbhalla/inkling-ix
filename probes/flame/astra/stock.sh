#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../../engine
mkdir -p build/air
tmp=$(mktemp -d "$PWD/.temp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
for f in "$e"/kernels/*.metal; do
  extra=()
  if [[ "$(<"$f")" == *'#include "gumbel.h"'* ]]; then extra=(-ffp-contract=off); fi
  taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math "${extra[@]+"${extra[@]}"}" -Wall -Wno-unused-variable -c "$f" -o "build/air/$(basename "$f" .metal).air"
done
for name in packed head_table; do
  test -d "$e/build-instruct/$name"
  ln -sfn "$(cd "$e/build-instruct" && pwd)/$name" "build/$name"
done
awk '{for (i=1; i<=NF && n<26; ++i) {print $i; n++}}' "$e/tests/data/prompt.ids" > build/ids26
