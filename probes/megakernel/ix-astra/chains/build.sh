#!/bin/bash
# From the repository root run bash probes/megakernel/ix-astra/chains/build.sh
set -euo pipefail
cd "$(dirname "$0")"
engine=../../../../engine
kernels="$engine/kernels"
tmp=$(mktemp -d "$PWD/.build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp" CLANG_MODULE_CACHE_PATH="$tmp/modules"
# Keep the original kernel intact. Copy its prefix through the last reduction.
python3 - "$kernels/attention.metal" "$tmp/split.metal" <<'PY'
import sys
from pathlib import Path
src = Path(sys.argv[1]).read_text()
start = src.index('struct AttentionAllArgs')
end = src.index('    float4 g = gate[head * 32 + lane], o = acc / z * open;', start)
assert src[end:].strip() == """float4 g = gate[head * 32 + lane], o = acc / z * open;
    out[head * 32 + lane] = float4(bf(o.x * sigmoid(g.x)), bf(o.y * sigmoid(g.y)),
                                   bf(o.z * sigmoid(g.z)), bf(o.w * sigmoid(g.w)));
}"""
prefix = src[:src.index('// (L7,')] + src[start:end]
prefix = prefix.replace('kernel void attention_all(', 'kernel void ungated(')
prefix = prefix.replace('device const float4 *gate [[buffer(16)]], ', '')
assert 'gate[' not in prefix and 'buffer(16)' not in prefix
# The untimed reference additionally dumps local scores after the original barrier.
original = src[src.index('kernel void attention_all('):]
ref = original.replace('kernel void attention_all(', 'kernel void ref_scores(')
at = ref.index('    for (uint i = 0; i < 8; i++) top = max(top, tops[i]);')
ref = ref[:at] + """    if (!dyn) {
        for (uint d = tid; d <= a.pos - a.first; d += 256)
            scoreOut[head * a.cap + d] = scoresS[d];
    }
""" + ref[at:]
# K and V written to the cache by the original owner include the current
# row. The next dispatch may read them after the buffer barrier.
prep = original[:original.index('    float4 qv4 =')]
prep = prep.replace('kernel void attention_all(', 'kernel void prepare_chains(')
prep = prep.replace('device const float4 *gate [[buffer(16)]], device float4 *out [[buffer(17)]],',
                    'device float *bias [[buffer(17)]],')
assert 'buffer(16)' not in prep
prep = prep.replace('threadgroup float biasS[1024];', 'device float *biasS = bias + head * 1024;')
prep = prep.replace('    threadgroup float scoresS[1024];','')
prep = prep.replace('    threadgroup float tops[8], zs[8];','')
prep = prep.replace('    threadgroup float4 accs[8][32];','')
extra = ref + prep + "}\n" + Path("chains.metal").read_text()
Path(sys.argv[2]).write_text(prefix + '    out[head * 32 + lane] = acc / z * open;\n}\n' + extra)
PY
for src in "$kernels"/{dense,whole,attention}.metal "$tmp/split.metal" ../apply.metal; do
    taskpolicy -b nice -n 19 xcrun metal -O2 -fno-fast-math -I "$kernels" -c "$src" -o "$tmp/$(basename "$src" .metal).air"
done
taskpolicy -b nice -n 19 xcrun metallib "$tmp"/*.air -o "$tmp/chains.metallib"
taskpolicy -b nice -n 19 swiftc -O -j 2 -module-cache-path "$tmp/modules" "$engine/Weights.swift" "$engine/Table.swift" main.swift -o "$tmp/chains"
mv "$tmp/chains.metallib" "$tmp/chains" .
