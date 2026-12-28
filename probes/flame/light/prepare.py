"""Instrument a disposable copy, never the engine checkout."""
import sys
from pathlib import Path

engine, tmp = map(Path, sys.argv[1:])
src = (engine / "Engine.swift").read_text()


def replace(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)


replace("final class Engine {", """final class Engine {
    var mode = "base"
    var frozen: MTLBuffer!
    var stopVisit = 8
""")
# The ordinary encode prefix initializes every input of the chosen visit.
replace("let target = l % 6 == 0 ? next : partial", """if v >= stopVisit { return }
            let target = l % 6 == 0 ? next : partial""")
replace("if let drafter {\n            then()", """if v == stopVisit { enc.endEncoding(); return cb }
        if let drafter {
            then()""")
replace("if profile == nil { return enc.memoryBarrier(scope: .buffers) }",
        """if mode == "resources" {
            return enc.memoryBarrier(resources: [scratch, keys, values, history])
        }
        if profile == nil { return enc.memoryBarrier(scope: .buffers) }""")
for name in ("attn_res", "attn_res_norm"):
    replace(f'groups("{name}", [at("R"), query,',
            f'groups("{name}", [plus != nil && mode == "oldRes" ? saved("R") : at("R"), query,')
# A preseeded output means the next live consumer sees the very same bytes.
# Only skip a stage whose input/output pairs are stable across replays.
replace('if bank == nil {\n            if boundary { attnResNorm',
        'if bank == nil {\n            if mode == "omitRes" {} else if boundary { attnResNorm')
replace('L + "mlp_norm.weight", at("moe_x")) }\n            then()',
        'L + "mlp_norm.weight", at("moe_x")) }\n            if mode != "omitRes" { then() }')
replace('if boundary { attnRes(blocks + [partial, A], query, 1, at("u")) }',
        'if mode == "omitRes" {} else if boundary { attnRes(blocks + [partial, A], query, 1, at("u")) }')
replace('plus: A, query, 1, at("u")) }\n            then()',
        'plus: A, query, 1, at("u")) }\n            if mode != "omitRes" { then() }')
replace('''        acrossTokens("swiglu", [at("h13"), at("gamma"), at("act")], 8 * 1152)
        then()
        quantise(nv, at("act"), at("actq"), rows: 8, cols: 1152)
        then()''', '''        tail(nv)''')
(tmp / "Engine.swift").write_text(src + "\n" + Path("Replay.swift").read_text())

moe = (engine / "kernels/moe.metal").read_text()
metal = Path("light.metal").read_text()
# Reuse the engine's activation expression and quantization logic, including ties.
act = moe.split("act[i] = ", 1)[1].split(";", 1)[0]
metal = metal.replace("ACTIVATION_EXPRESSION", act)
for kernel, end, marker in [
    ("quant_nvfp4_row", "kernel void quant_nvfp4(", "NV_BODY"),
    ("quant_mxfp8_row", "kernel void quant_mxfp8(", "MX_BODY"),
]:
    part = moe.split("inline void " + kernel, 1)[1].split(end, 1)[0]
    body = part.split("{", 1)[1].rsplit("}", 1)[0]
    body = body.replace("device const float *in = x + (row * blocks + b) * 16;", "")
    body = body.replace("x[b * 32 + i]", "in[i]")
    assert "in[i]" in body
    metal = metal.replace(marker, body)
(tmp / "light.metal").write_text(moe + "\n" + metal)
