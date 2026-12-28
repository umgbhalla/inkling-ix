"""Generate only the host switches and the two alternate indirect grids."""
from pathlib import Path
import sys

engine, out = map(Path, sys.argv[1:3])
join = sys.argv[3:] == ["join"]
lift = sys.argv[3:] == ["lift"]
plan = (engine / "kernels/plan.metal").read_text()


def replace(source, before, after):
    assert source.count(before) == 1, before
    return source.replace(before, after)


s = (engine / "Engine.swift").read_text()
followup = "Self.sharedScale" in s
if lift:
    original = (engine / "kernels/rowpair.metal").read_text()
    body, *instances = original.split('template [[host_name(')
    body = replace(body, " * 0x1p14f;", ";")
    body = replace(body, "fp8[scaleCode] * outer", "(fp8[scaleCode] * outer) * 0x1p14f")
    for width in (16, 8):
        name = f"rowpair_nvfp4_{width}_scale"
        instance, = [x for x in instances if x.startswith('"' + name + '"')]
        body += 'template [[host_name(' + replace(instance, name, f"wide_lift{width}")
    body = body.replace("e2m1_pair", "unscaled_pair").replace("rowpair", "lift_rows")
    (out / "lift.metal").write_text(body)
elif join:
    attention = (engine / "kernels/attention_matrix.metal").read_text()
    header = attention[:attention.index("    // 3-level tree")]
    header = replace(header, "kernel void attention_matrix(", "kernel void wide_join(")
    (out / "join.metal").write_text(header + Path(__file__).with_name("join.metal").read_text())
elif followup:
    # Keep the baseline and the candidate in separate translation units.
    # One chain spans 8 columns for NV and 16 for MX.
    original = (engine / "kernels/rowpair.metal").read_text()
    body, *instances = original.split('template [[host_name(')
    body = replace(body, "NVFP4 && USERS == 16 ? 2 : 1", "2")
    body = body.replace("c + d * 8]", "c + d * BLOCK]")
    body = replace(body, "rowBytes + c;", "rowBytes + c + d * BLOCK;")
    body = replace(body, "c / (2 * BLOCK)", "b / (2 * BLOCK)")
    for variant, tag in (("rowpair_nvfp4_8", "nv8"), ("rowpair_mxfp8_16", "mx16")):
        instance, = [x for x in instances if x.startswith('"' + variant + '"')]
        body += 'template [[host_name(' + replace(instance, variant, "wide_" + tag)
    (out / "share.metal").write_text(body.replace("rowpair", "share"))
else:
    rows = replace(plan, "kernel void plan_rowpair", "kernel void plan_rows")
    rows = replace(rows, "pairGrid[c * 3] = H / (c < 2 ? 32 : THIN_ROWS);",
                   "pairGrid[c * 3] = H / (c == 0 ? 64 : c == 1 ? 32 : THIN_ROWS);")
    (out / "plan_rows.metal").write_text(rows)

    users = replace(plan, "kernel void plan_rowpair", "kernel void plan_users")
    users = replace(users, "                t.count = min(16u, users - k);", """                t.count = min(16u, users - k);
                    // Class 0 is contiguous by expert. Pair successive wide tiles.
                    // A short tail of eight users or fewer stays in its own class.
                    if (k / 16 < mine[0]) {
                        if (k % 32 == 16) t.count = 0;
                        else if (users - k > 24) t.count = min(32u, users - k);
                    }""")
    (out / "plan_users.metal").write_text(users)

s = replace(s, "private enum VisitPlan {", "enum VisitPlan {")
s = replace(s, "            pipes[name] = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!)",
            """            if name.hasPrefix("wide_") || name == "plan_rows" || name == "plan_users" {
                if let fn = lib.makeFunction(name: name) {
                    do {
                        let p = try device.makeComputePipelineState(function: fn)
                        print("CAP \\(name) width=\\(p.threadExecutionWidth) threads=\\(p.maxTotalThreadsPerThreadgroup) bytes=\\(p.staticThreadgroupMemoryLength)")
                        let need = ["wide_rows", "wide_users", "wide_join"].contains(name) ? 256 : 128
                        if p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= need &&
                           p.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength { pipes[name] = p }
                    } catch { print("UNAVAILABLE \\(name) \\(error)") }
                }
                continue
            }
            pipes[name] = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!)""")
s = replace(s, '    func at(_ name: String, _ floats: Int = 0) -> Ref { (scratch, arena.offsets[name]! + floats * 4) }',
            '''    var lab = "stock"
    var labCalls = 0
    var capture: MTLBuffer?
    var labVisit = 0
    func supports(_ tag: String) -> Bool {
        pairedRowsAvailable && pipes["wide_" + tag] != nil && (!["rows", "users"].contains(tag) || pipes["plan_" + tag] != nil)
    }
    func at(_ name: String, _ floats: Int = 0) -> Ref {
        if let b = capture, name == "tiles" || name == "grid" {
            return (b, labVisit * 65536 + (name == "grid" ? 0 : 256) + floats * 4)
        }
        return (scratch, arena.offsets[name]! + floats * 4)
    }''')
s = replace(s, '        let L = "layers.\\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), boundary = l % 6 == 0',
            '        labVisit = v\n        let L = "layers.\\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), boundary = l % 6 == 0')
if lift:
    s = replace(s, '        pairedRowsAvailable && pipes["wide_" + tag] != nil && (!["rows", "users"].contains(tag) || pipes["plan_" + tag] != nil)',
                '''        guard pairedRowsAvailable, let a = pipes["wide_lift16"], let b = pipes["wide_lift8"] else { return false }
        return a !== pipes["rowpair_nvfp4_16_scale"] && b !== pipes["rowpair_nvfp4_8_scale"]''')
    s = replace(s, '                indirect(kernel,',
                r'''                let change = pair && nv && lab == "lift"
                if change { labCalls += 1 }
                indirect(change ? "wide_lift\(width)" : kernel,''')
elif join:
    s = replace(s, '            group("attention_matrix", attnRefs, args,',
                '''            if lab == "join" { labCalls += 1 }
            group(lab == "join" ? "wide_join" : "attention_matrix", attnRefs, args,''')
elif followup:
    s = replace(s, '                let threads = pair ? Self.pairedThreads[kernel]! : 32',
                """                let change = pair && ((lab == "nv8" && nv && width == 8)
                                  || (lab == "mx16" && !nv && width == 16))
                if change { labCalls += 1 }
                let threads = change ? 128 : (pair ? Self.pairedThreads[kernel]! : 32)""")
    s = replace(s, "                indirect(kernel,", '                indirect(change ? "wide_" + lab : kernel,')
else:
    s = replace(s, '                group(pair ? "plan_rowpair" : "plan_experts", refs, plan, 1, by: 128, token: 0)',
                '''                let alternate = pair && nv && (lab == "users" || lab == "rows")
                    let planner = alternate ? "plan_" + lab : (pair ? "plan_rowpair" : "plan_experts")
                    group(planner, refs, plan, 1, by: 128, token: 0)''')
    s = replace(s, '                indirect(prefix + "\\(nv ? "nvfp4" : "mxfp8")_\\(width)",',
                '''                let change = pair && width == 16 && nv && lab != "stock"
                    if change { labCalls += 1 }
                    let nameForGrid = change ? "wide_" + lab : prefix + "\\(nv ? "nvfp4" : "mxfp8")_\\(width)"
                    indirect(nameForGrid,''')
    s = replace(s, "grid, by: pair ? 256 : 32)", 'grid, by: change && lab == "scale" ? 128 : (pair ? 256 : 32))')
# Read only the live coda residual for each row. The prompt has no output head.
s = replace(s, "    func finalState(_ t: Int)", """    func labResidual(_ t: Int) -> UnsafeRawPointer {
        let r = slot(4)
        return UnsafeRawPointer(r.0.contents() + r.1 + t * arena.size)
    }
    func finalState(_ t: Int)""")
(out / "Engine.swift").write_text(s)
