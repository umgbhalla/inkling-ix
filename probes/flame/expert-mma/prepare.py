"""Instrument only the temporary copy of Cut and its engine."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
cut = root / "probes/flame/cut"
moe = (root / "engine/kernels/moe.metal").read_text()
src = Path(__file__).parent


def replace(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


# Share the exact quantizer through selection of the two scales. Before
# applying the row gain, q/s is exactly the selected half-integer.
quant = moe[moe.index("inline void quant_nvfp4_row"):moe.index("kernel void quant_nvfp4(")]
quant = replace(quant, "quant_nvfp4_row", "lab_nv_row")
quant = replace(quant, "    for (uint i = 0; i < 16; i++) y[(row * blocks + b) * 16 + i] = (err4 < err6 ? q4[i] : q6[i]) * (amax / 1536.0f);", """
    device float *dst = y + row * blocks * 16;
    float s = err4 < err6 ? s4 : s6;
    for (uint i = 0; i < 16; i++) {
        float q = err4 < err6 ? q4[i] : q6[i];
        reinterpret_cast<device half *>(dst)[b * 16 + i] = half(s > 0 ? q * 2.0f / s : 0.0f);
    }
    dst[blocks * 8 + b] = s;
    if (b == 0) dst[blocks * 9] = amax / 1536.0f;""")
wrapper = moe[moe.index("kernel void quant_nvfp4_chunk"):moe.index("// (X2)")]
wrapper = wrapper.replace("quant_nvfp4_chunk", "lab_nv").replace("quant_nvfp4_row", "lab_nv_row")
wrapper = replace(wrapper, "constant uint &stride", "constant uint2 &args")
wrapper = replace(wrapper, "g.y * stride", "g.y * args.x")
(root / "lab.metal").write_text(moe + "\n" + quant + wrapper + (src / "expert.metal").read_text())

engine = cut / "build/Engine.swift"
s = engine.read_text()
q = "    private func quantise(_ nv: Bool, _ x: Ref, _ y: Ref, rows: Int, cols: Int) {"
s = replace(s, q, """
    private func arithmetic(_ nv: Bool) -> String? {
        let fmt = nv ? "nv" : "mx"
        if Cut.on(fmt + "a") { return fmt + "a" }
        if Cut.on(fmt + "b") { return fmt + "b" }
        return nil
    }
""" + q + """
        if arithmetic(nv) != nil {
            let args = SIMD2(UInt32(arena.size / 4), UInt32(cols))
            bind(nv ? "lab_nv" : "lab_mx", [x, y], args, token: active.lowerBound)
            enc.dispatchThreadgroups(MTLSize(width: nv ? rows : rows * cols / 128, height: active.count, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: nv ? cols / 16 : 128, height: 1, depth: 1))
            return
        }""")
anchor = "        enc.setBuffer(fp8Table, offset: 0, index: 8)"
s = replace(s, anchor, anchor + """
        if let variant = arithmetic(nv) {
            let refs = [weight(name), weight(name + "_scale")] + extra
            let args = (UInt32(cols), UInt32(perSlot ? 1 : 0), UInt32(arena.size / 4))
            if active.count == 1 {
                groups(variant + "_one", refs + [at("ids"), x, y], args, 8 * H / 8, by: 32)
            } else {
                // The short planner only writes nonempty grids for pair and family-of-four tiles.
                precondition(active.count <= 8 && Cut.on("plan"))
                for i in [2, 3] {
                    let tile = at("tiles", (i + 3) % 4 * Self.tileSpan * Self.tileWords)
                    indirect(variant + "_tile", refs + [tile, x, y], args, at("grid", i * 3), by: 32)
                }
            }
            return
        }""")
engine.write_text(s)
host = cut / "main.swift"
s = host.read_text()
s = replace(s, 'mode == "matrix"', 'mode == "arithmetic"')
s = replace(s, 'guard names == Cut.variant.union(["matrix"]) else { fail("only matrix may differ in numerical mode") }', '''
        let extra = names.subtracting(Cut.variant)
        guard Cut.variant == ["plan","team3_24","down8"], names.isSuperset(of: Cut.variant),
              !extra.isEmpty, extra.isSubset(of: ["nva","nvb","mxa","mxb"]),
              extra.intersection(["nva","nvb"]).count <= 1, extra.intersection(["mxa","mxb"]).count <= 1
        else { fail("bad expert pair") }''')
s = s[:s.index("        let calls = chosen.filter")] + r'''        for tag in names.subtracting(Cut.variant) {
            let count = tag.hasPrefix("nv") ? 88 : 8
            let quant = tag.hasPrefix("nv") ? "lab_nv" : "lab_mx"
            let name = tag + (width == 1 ? "_one" : "_tile")
            guard chosen.filter({ $0.name == name }).count == count * (width == 1 ? 1 : 2),
                  chosen.filter({ $0.name == quant }).count == count else { fail("inactive expert pair: \(tag)") }
        }
''' + s[s.index("    }\n    for i in 0..<4 {"):]
s = replace(s, "[M] matrix changed_ids=", "[M] experts changed_ids=")
s = replace(s, "            reference = actual", '''            let trialMS = (c.gpuEndTime - c.gpuStartTime) * 1e3
            print("[M] candidate_ms=\\(trialMS)")
            let stockMS = (first.gpuEndTime - first.gpuStartTime) * 1e3
            if gpuMS + Double(3 + reps) * trialMS + Double(reps + 2 + 2 * ((reps+7)/8)) * stockMS > 1780 {
                fail("projected burst too long, lower reps")
            }
            reference = actual''')
host.write_text(s)
