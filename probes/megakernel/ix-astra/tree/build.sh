#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e=../../../../engine
mkdir -p build
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
# Only the private recorder sees the extended pick output. Preserve every
# operation selecting the winning token and the predecessor for the next slot.
python3 - "$e" "$tmp" <<'PY'
from pathlib import Path
import sys
e,tmp=map(Path,sys.argv[1:])
s=(e/'kernels/drafter.metal').read_text()
needle='            out[SLOTS - 1 + slot] = as_type<uint>(1 / total);'
assert s.count(needle)==1
s=s.replace(needle,needle+'''
            for (uint j = 0; j < 16; j++) {
                uint dst = 14 + 32 * slot + 2 * j;
                out[dst] = ids[slot][j];
                out[dst + 1] = as_type<uint>(score[j]);
            }''')
(tmp/'capture.metal').write_text(s)
s=(e/'Drafter.swift').read_text()
needle='out = make((Self.slots - 1) * 8)'
assert s.count(needle)==1
s=s.replace(needle,'out = make((Self.slots - 1) * 34 * 4)')
s=s.replace('enc.setComputePipelineState(pipes[kernel]!)','enc.setComputePipelineState(kernel == "draft_pick" ? recorder : pipes[kernel]!)')
s+='''
extension Drafter {
    var candidates: UnsafeBufferPointer<UInt32> {
        UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: UInt32.self) + 14, count: 7*32)
    }
}
'''
(tmp/'Drafter.swift').write_text(s)
PY
taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$e/kernels" -c "$tmp/capture.metal" -o "$tmp/capture.air"
taskpolicy -b nice -n 19 xcrun metallib "$tmp/capture.air" -o "$tmp/capture.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$e"/{Weights,Profile,Table,Engine,Draft}.swift \
    "$tmp/Drafter.swift" main.swift -o "$tmp/record"
mv "$tmp/record" "$tmp/capture.metallib" build/
