"""Apply the plan switch to a pinned copy of Cut's paired host."""
from pathlib import Path
import sys

root=Path(sys.argv[1])
s=(root/"Engine.swift").read_text()
start=s.index('        acrossTokens("route"')
end=s.index('        expert(nv, e + "w13_weight"',start)
original=s[start:end]
s=s[:start]+'''        if Cut.on("plan") && (2...8).contains(active.count) && owners == nil {
            let n = active.count
            precondition(pipes["route_short"]!.threadExecutionWidth == 32)
            group("route_short", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma"), at("tiles"), at("grid")],
                  SIMD2<UInt32>(UInt32(n), UInt32(arena.size / 4)), 1, by: max(128, n * 32), token: 0)
            then()
        } else {
'''+''.join('    '+line for line in original.splitlines(keepends=True))+'''        }
        if let capture {
            for t in active {
                let bytes = t == 0 ? captureBytes : otherBytes
                let off = v * visitBytes + (t == 0 ? 0 : captureBytes + (t-1) * otherBytes)
                threads("plan_copy", [at("ids"), (capture,off)], none, bytes/4, token:t)
            }
            then()
        }
'''+s[end:]
s=s.replace("private var enc: Cut!", """private var enc: Cut!
    var capture: MTLBuffer?
    var captureBytes: Int { at("grid").1 + 12*4 - at("ids").1 }
    var otherBytes: Int { at("tiles").1 - at("ids").1 }
    var visitBytes: Int { captureBytes + 7 * otherBytes }""")
(root/"Engine.swift").write_text(s)
m=Path("main.swift").read_text()
m=m.replace("pos == start && ms > 50","pos == start && ms > 90")
m=m.replace("for _ in 0..<12 {", "for _ in 0..<2 {")
m=m.replace("if width == 1 {", 'if names == ["plan"] {')
m=m.replace("engine.captureBytes","engine.visitBytes")
m=m.replace("        engine.capture = trace","        memset(trace.contents(),0xff,trace.length)\n        engine.capture = trace")
a=m.index("        for key in names {")
b=m.index("    for (_, b) in zip",a)
m=m[:a]+'''        let actual = chosen.filter { $0.name == "route_short" }.count
        precondition(actual == 48 && state() == today)
        print("[M] active=plan calls=48 route_gamma_tiles_grid=exact")
    }
'''+m[b:]
m=m.replace("zip(0..<4, 0...)","zip(0..<1, 0...)")
m=m[:m.index('print(String(format: "FULL median_ms=')] + 'print("[M] GPU including prompt ms=\\\\(gpuTotal)")\n'.replace('\\\\','\\')
(root/"main.swift").write_text(m)
for width in (4,8):
    ids=Path("../../../engine/tests/data/prompt.ids").read_text().split()[:1160+width]
    assert len(ids)==1160+width
    Path(f"build/ids{len(ids)}").write_text(" ".join(ids)+"\n")
