#!/bin/bash
# Builds build/cut from the engine sources, with every dispatch and barrier going through Cut.
set -euo pipefail
cd "$(dirname "$0")"; e=../../../engine; out=${CUT_OUT:-build}; mkdir -p "$out"
python3 - "$e/Engine.swift" "$out/Engine.swift" <<'PY'
import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
sub('private var enc: MTLComputeCommandEncoder!', 'private var enc: Cut!')
sub('enc = cb.makeComputeCommandEncoder(descriptor: pass)!', 'enc = Cut(cb.makeComputeCommandEncoder(descriptor: pass)!)')
sub('enc.setComputePipelineState(pipes[kernel]!)', 'enc.start(kernel); enc.setComputePipelineState(pipes[kernel]!)')
sub('profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))', 'enc.matrix = matrix.split(separator: ".").suffix(2).joined(separator: ".")')
sub('Sampling.bind(sampling, kernel, enc,', 'Sampling.bind(sampling, kernel, enc.real,')
sub('acrossTokens("route", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma")], 1, by: 32)',
    'acrossTokens("route", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma")], 1, by: 32)\n'
    '            enc.pinExperts(at("ids"), visit: v, tokens: active, stride: arena.size / 4)')
s = s.replace('drafter.keep(enc,', 'drafter.keep(enc.real,').replace('drafter.read(enc,', 'drafter.read(enc.real,')
open(sys.argv[2], 'w').write(s)
PY
python3 variants.py "$out/Engine.swift"
taskpolicy -b nice -n 19 swiftc -O -j 2 Cut.swift main.swift "$out/Engine.swift" $e/{Weights,Profile,Table,Draft,Drafter}.swift -o "$out/cut"
