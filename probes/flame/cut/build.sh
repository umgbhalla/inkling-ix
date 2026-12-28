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
sub('enc.setComputePipelineState(pipes[kernel]!)', 'enc.start(kernel); enc.setComputePipelineState(pipes[kernel]!)', 2)
sub('profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))', 'enc.matrix = matrix.split(separator: ".").suffix(2).joined(separator: ".")')
# Leave-outs must not change the experts, the tiles or the rows that the head gathers. See Cut.pin.
def after(a, pin): sub(a, a + '\n' + pin)
ids = '(at("ids"), n * 8, arena.size / 4)'
after('acrossTokens("route", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma")], 1, by: 32)',
      f'            enc.pin([{ids}], slot: v)')
# At most 64 picks: 21 tiles of three or four users, 64 of one or two.
after('plan, 1, by: max(128, n * 32), token: 0)',
      f'            enc.pin([{ids}, (at("grid"), 12, 8), (at("tiles", Self.tileSpan * Self.tileWords), 21 * Self.tileWords, 8),\n'
      '                     (at("tiles", 2 * Self.tileSpan * Self.tileWords), 64 * Self.tileWords, 8)], slot: v)')
after('cap: UInt32(VOCAB), ng: 128), 128, by: 256, token: 0)\n        }',
      '        enc.pin([((headCtrl, 0), 5 * n, 8), ((headFargs, 0), 3 * n, 8)], slot: 48)')
after('cap: UInt32(HEAD_CAP), ng: 128), 128, by: 256)',
      '                enc.pin([(ctrl, 5, 8), ((headFargs, 0), 3, 8)], slot: 48 + i)')
s = s.replace('drafter.keep(enc,', 'drafter.keep(enc.real,').replace('drafter.read(enc,', 'drafter.read(enc.real,')
open(sys.argv[2], 'w').write(s)
PY
python3 variants.py "$out/Engine.swift"
taskpolicy -b nice -n 19 swiftc -O -j 2 Cut.swift main.swift "$out/Engine.swift" $e/{Weights,Profile,Table,Draft,Drafter}.swift -o "$out/cut"
