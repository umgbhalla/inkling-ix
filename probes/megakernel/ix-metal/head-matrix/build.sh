#!/bin/bash
# Builds the lab head-matrix probe and its own metallib from stock engine kernels + head_matrix.metal.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../../../.. && pwd)"
e="$root/engine"
mkdir -p build
rm -rf build/air && mkdir -p build/air
for f in "$e/kernels/dense.metal" "$e/kernels/head_screen.metal" "$PWD/head_matrix.metal"; do
  taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$e/kernels" -Wall -Wno-unused-variable -c "$f" -o "build/air/$(basename "$f" .metal).air"
done
xcrun metallib build/air/dense.air build/air/head_screen.air build/air/head_matrix.air -o build/head_matrix.metallib
ln -sfn "$(cd "$e/build-instruct" && pwd)/head_table" build/head_table
taskpolicy -b nice -n 19 swiftc -O -j 2 main.swift -o build/head_matrix_probe
shasum -a 256 build/head_matrix_probe build/head_matrix.metallib head_matrix.metal main.swift
