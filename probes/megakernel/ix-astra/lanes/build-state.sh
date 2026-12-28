#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
e="$(cd "${1:-../../../../../inkling-ix-check-step/engine}" && pwd)"
out="$e/build-instruct"
mkdir -p build/control
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
for file in ix.metallib head_table draft_head.bin packed; do
    test -e "$out/$file"
    ln -sfn "$out/$file" "build/control/$file"
done
test ! -e build/control/lanes
# Compile private read access into this test only. Count dispatches to
# distinguish a matched fallback from a matched optimized path.
python3 - "$e" "$tmp" <<'PY'
import sys
from pathlib import Path
e,tmp=map(Path,sys.argv[1:])
s=(e/'Engine.swift').read_text()
target='                return group("lane_step",'
assert s.count(target)==1
s=s.replace('final class Engine {','final class Engine {\n    var laneDispatches = 0')
s=s.replace(target,'                laneDispatches += 1\n'+target)
(tmp/'Engine.swift').write_text(s)
(tmp/'Drafter.swift').write_text((e/'Drafter.swift').read_text()+'''
extension Drafter {
    var probeBuffers: [MTLBuffer] { [feats,keys,values] }
}
''')
PY
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$e"/{Weights,Profile,Table,Draft}.swift \
    "$tmp/Engine.swift" "$tmp/Drafter.swift" state.swift -o "$tmp/state"
mv "$tmp/state" build/state
