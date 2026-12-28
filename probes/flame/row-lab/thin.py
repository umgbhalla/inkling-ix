"""Prepare a private copy of Cut and the two lifted-scale entry points."""
from pathlib import Path
import sys

tmp = Path(sys.argv[1])
engine = tmp / "engine"
cut = tmp / "probes/flame/cut"


def replace(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


# Isolate the new pipeline so the baseline is compiled unchanged.
moe = (engine / "kernels/moe.metal").read_text()
decode = moe[moe.index("inline float2 e2m1_pair"):moe.index("// (Q1, Q3, Q6)")]
body = moe[moe.index("struct TileArgs"):moe.index("// 16 rows of one expert")]
define = moe[moe.index("#define EXPERT_TILE"):moe.index('EXPERT_TILE("expert_nvfp4_16"')]
instances = [line for line in moe.splitlines() if line.startswith('EXPERT_TILE("expert_nvfp4_')
             and "expert_thin" in line]
assert len(instances) == 2
decode = replace(decode, " * 0x1p14f;", ";").replace("e2m1_pair", "unscaled_pair")
body = replace(body, "fp8[s[r][i / 2]] * outer;", "(fp8[s[r][i / 2]] * outer) * 0x1p14f;")
body = body.replace("e2m1_pair", "unscaled_pair")
tile = next(line for line in moe.splitlines() if line.startswith("struct Tile {"))
source = '\n'.join(['#include "common.h"', tile, decode, body, define, *instances])
source = source.replace("thin_rows", "lift_rows").replace("expert_thin", "lift_thin")
(tmp / "lift.metal").write_text(source.replace('"expert_nvfp4_', '"lift_nvfp4_') + "\n")

host = engine / "Engine.swift"
s = replace(host.read_text(), 'let prefix = pair ? "rowpair_" : "expert_"',
            r'''let lift = nv && width <= 4 && Cut.on("lift\(width)")
                let prefix = lift ? "lift_" : pair ? "rowpair_" : "expert_"''')
host.write_text(s)

# Match the recorded list: last 256 prefix tokens read in matrix mode,
# exact checks with real routing and the production planner in both arms.
main = cut / "main.swift"
s = replace(main.read_text(), "reading: !Cut.pairing", "reading: true")
s = replace(s, "for _ in 0..<2 { let cb = encode();", "for _ in 0..<1 { let cb = encode();")
s = replace(s, "    var reference = today", r'''    for size in [4, 2] {
        let expected = names.contains("lift\(size)") ? 88 : 0
        guard changes["lift_nvfp4_\(size)", default: 0] == expected,
              changes["expert_nvfp4_\(size)", default: 0] == -expected else { fail("wrong pipeline delta") }
    }
    // Untimed snapshots. Capture live plans in each arm, never replay them.
    func plans(_ make: () -> MTLCommandBuffer) -> [[UInt32]] {
        Cut.freeze = .record
        let cb = make()
        Cut.freeze = .off
        cb.commit(); spent += finish(cb)
        guard state() == today else { fail("different state capturing live plans") }
        var hist = [Int](repeating: 0, count: 5)
        let visits = (0..<48).map { v -> [UInt32] in
            let n = width * 8
            let data = Cut.recorded(v, n + 12 + (21 + 64) * 18)
            var picks = Set<UInt32>()
            var result = Array(data.prefix(n + 12))
            for (size, offset, count) in [(4, n + 12, Int(data[n+7])), (2, n + 12 + 21*18, Int(data[n+10]))] {
                guard count <= (size == 4 ? 21 : 64) else { fail("bad tile count") }
                for j in 0..<count {
                    let b = offset + j * 18, users = Int(data[b+1])
                    guard (size-1...size).contains(users) else { fail("wrong tile class") }
                    if v < 44 { hist[users] += 1 }
                    for index in data[b+2..<b+2+users] {
                        guard index < n, picks.insert(index).inserted, data[Int(index)] == data[b] else { fail("bad item") }
                    }
                    result.append(contentsOf: data[b..<b+2+users])
                }
            }
            guard picks.count == n else { fail("missing picks") }
            return result
        }
        guard hist[1] + hist[2] > 0 && hist[3] + hist[4] > 0 else { fail("empty grid") }
        print("[M] NV tiles by actual users 1..4", hist.dropFirst().map(String.init).joined(separator: ","))
        return visits
    }
    let baselinePlans = plans { encode() }
    guard plans(other) == baselinePlans else { fail("different routes or tiles") }
    var reference = today''')
main.write_text(s)
build = cut / "build.sh"
build.write_text(replace(build.read_text(), "swiftc -O -j 2", "swiftc -O -j 1"))
