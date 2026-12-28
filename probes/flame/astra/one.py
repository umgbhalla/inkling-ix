"""Generate one-token score-team variants from the pinned engine in the build directory."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
metal = root / "kernels/attention.metal"
source = metal.read_text()
a = source.index("template <bool ApplyGate>\nkernel void attention_one(")
b = source.index('template [[host_name("attention_all")]]', a)
c = source.index("// L17", b)
body, aliases = source[a:b], source[b:c]


def replace(s, old, new, expected=1):
    assert s.count(old) == expected, (old, s.count(old))
    return s.replace(old, new)


# Keep both old kernels for the control arm. Specialize each new score stride at compile time.
body = replace(body, "<bool ApplyGate>", "<bool ApplyGate, uint Team>")
body = replace(body, "attention_one(", "attention_wide(")
body = replace(body, "tops[8]", "tops[Team]")
body = replace(body, "} else {\n        qrawv", "} else if (tid < 256) {\n        qrawv")
body = replace(body, "} else {\n        float sQ", "} else if (tid < 256) {\n        float sQ")
body = replace(body, "dist += 256", "dist += 32 * Team")

a = body.index("    uint own =")
b = body.index("    for (uint i = 0; i < 8; i++) top")
c = body.index("    threadgroup_barrier", b)
scores = replace(body[a:b], "& 7u", "% Team")
scores = replace(scores, "j += 8", "j += Team", 3)
scores = replace(scores, "row += 8", "row += Team")
sums = replace(body[b:c], "i < 8", "i < Team")
sums = replace(sums, "sg == own", "sg == ((a.pos - a.first) & 7u)")
sums = "    if (sg < 8) {\n" + "".join("    " + line for line in sums.splitlines(True)) + "    }\n"
final = replace(body[c:], "    z = 0;\n    acc =", "    float z = 0;\n    float4 acc =")
wide = body[:a] + scores + sums + final
assert wide.count("threadgroup_barrier") == body.count("threadgroup_barrier") == 4
for team in (16, 24, 32):
    spec = replace(aliases, "attention_one<", "attention_wide<", 2)
    spec = replace(spec, ">(", f", {team}>(", 2)
    spec = replace(spec, '")]] kernel', f'{team}")]] kernel', 2)
    wide += spec
metal.write_text(source + "\n" + wide + """
kernel void one_copy(device const uint *x [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    out[i] = x[i];
}
""")

host = root / "Engine.swift"
s = host.read_text()
s = replace(s, "private var enc: Cut!", """private var enc: Cut!
    var capture: MTLBuffer?
    var captureBytes: Int { 4 * (2 * 3072 + 24 * cap) }""")
s = replace(s, "let overlapGate = owners", 'let overlapGate = !Cut.on("forceGated") && owners')
s = replace(s, 'let kernel = gateInput == nil ? "attention_all" : "attention_ungated"', '''
                let team = Cut.on("one16") ? 16 : Cut.on("one24") ? 24 : Cut.on("one32") ? 32 : 8
                let base = gateInput == nil ? "attention_all" : "attention_ungated"
                let kernel = team == 8 ? base : base + String(team)'''.strip())
s = replace(s, "                      24, by: 256, token: t)", "                      24, by: 32 * team, token: t)")
s = replace(s, "            if let layout, let z = layout.matrices[a + \"wo_ud.weight\"] {", '''
            if let capture {
                let off = v * captureBytes
                threads("one_copy", [at("q"), (capture,off)], none, 3072, token: 0)
                threads("one_copy", [at("attn"), (capture,off + 3072 * 4)], none, 3072, token: 0)
                if isGlobal {
                    threads("one_copy", [at("score"), (capture,off + 6144 * 4)], none, 24 * cap, token: 0)
                }
                then()
            }
            if let layout, let z = layout.matrices[a + "wo_ud.weight"] {''')
host.write_text(s)


m = Path("main.swift").read_text()
m = replace(m, "for _ in 0..<12 {", "for _ in 0..<2 {")
a = m.index("    if width == 1 {")
b = m.index("    var ab:", a)
m = m[:a] + r'''    guard width == 1, start < KVLayout.block, names.count == 1,
          let team = ["one16":16, "one24":24, "one32":32][args[8]] else { fail("invalid one-token case") }
    let trace = engine.device.makeBuffer(length:48 * engine.captureBytes, options:.storageModeShared)!
    for force in [true, false] {
        let base = force ? "attention_all" : "attention_ungated"
        let wide = base + String(team)
        guard let p = engine.pipes[wide], p.threadExecutionWidth == 32,
              p.maxTotalThreadsPerThreadgroup >= team * 32 else { fail("unsupported \(wide)") }
        func capture(_ candidate: Bool) -> Data {
            memset(trace.contents(), 0, trace.length)
            engine.capture = trace
            Cut.variant = candidate ? names : []
            if force { Cut.variant.insert("forceGated") }
            Cut.log = []
            let cb = encode()
            let listing = Cut.log!
            Cut.log = nil
            Cut.variant = []
            engine.capture = nil
            let want = candidate ? wide : base
            let wo = force ? "windowed_wo" : "windowed_wo_gated"
            let attn = listing.filter { $0.name.hasPrefix("attention_all") || $0.name.hasPrefix("attention_ungated") }
            guard attn.count == 48, attn.allSatisfy({ $0.name == want && $0.groups == 24 }),
                  listing.filter({ $0.name == wo }).count == 48,
                  !listing.contains(where: { $0.name == "apply_gate" || $0.name == "attention_blocks" })
            else { fail("unexpected dispatches for \(want) and \(wo)") }
            cb.commit()
            spent += finish(cb)
            guard state() == today else { fail("DIFFERENT state \(want)", status:1) }
            return Data(bytes:trace.contents(), count:trace.length)
        }
        let a = capture(false), b = capture(true)
        if a != b {
            let byte = a.indices.first { a[$0] != b[$0] }!
            fail("DIFFERENT \(wide) visit \(byte / engine.captureBytes) byte \(byte % engine.captureBytes)", status:1)
        }
        print("[M] control=\(base) active=\(wide) calls=48 q_attn_global_scores_state=exact threads=\(team*32)")
    }
    let check = other()
    check.commit()
    spent += finish(check)
    guard state() == today else { fail("DIFFERENT uninstrumented state", status:1) }
''' + m[b:]
m = m[:m.index('print(String(format: "FULL median_ms=')] + r'''print("[M] pos=\(start) GPU including prompt ms=\(gpuTotal)")
'''
(root / "main.swift").write_text(m)
for n in (26, 129, 257, 513, 1168):
    ids = Path("../../../engine/tests/data/prompt.ids").read_text().split()[:n]
    assert len(ids) == n
    Path(f"build/one/ids{n}").write_text(" ".join(ids) + "\n")

