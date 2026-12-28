"""Generate the experiment in a temporary directory using the live engine sources."""
from pathlib import Path
import sys

engine, tmp = map(Path, sys.argv[1:])
swift = (engine/"Engine.swift").read_text()


def replace(old, new):
    global swift
    assert swift.count(old) == 1, old
    swift = swift.replace(old, new)


replace("final class Engine {", """final class Engine {
    var wideMode = "stock"
    var plans: [Plan] = []
    var cursor = 0
    var scores: MTLBuffer!
    var audit: MTLBuffer?
""")
for kernel, buffers, n in [("attn_res", 'at("R"), query, out', "queries"),
                           ("attn_res_norm", 'at("R"), query, weight(gain), out', "1")]:
    replace(f'groups("{kernel}", [{buffers}], a, 1, by: 768)',
            f'wideResidual("{kernel}", [{buffers}], a, sources, {n})')
replace('gemv(a + "wq_du.weight", xi[0]', '''early(2*v)
        gemv(a + "wq_du.weight", xi[0]''')
replace('expert(nv, e + "w2_weight",', '''early(2*v+1)
        expert(nv, e + "w2_weight",''')
replace('        if let drafter {\n            then()', '''        if active.count == 1 && heads == 0 {
            attnResNorm(blocks + [partial], weight("attn_res.output_query"), "norm.weight", at("y"))
            then()
        }
        if let drafter {
            then()''')
(tmp/"Engine.swift").write_text(swift + "\n" + Path("Wide.swift").read_text())
moe = (engine/"kernels/moe.metal").read_text()
stream = (engine/"kernels/stream.metal").read_text()
mx = Path("light.metal").read_text().split("kernel void light_mx_simd(", 1)[1]
mx = mx.split("float v = x[i];", 1)[1].split("}", 1)[0]
metal = Path("wide.metal").read_text().replace("// MX_SIMD","float v = x[i];" + mx)
metal += "\ninline float e4m3(float x) {" + moe.split("inline float e4m3(float x) {", 1)[1].split("}",1)[0]+"}\n"
metal = metal.replace('kernel void wide_mx', 'inline float e4m3(float x);\nkernel void wide_mx')
# The late kernel loads all source vectors to form the weighted output.
# Only the last vector needs scoring, so replace the score fold but retain
# the exact upstream softmax, output FMAs and optional normalization.
for norm in (False, True):
    kernel = "attn_res_norm" if norm else "attn_res"
    text = stream[stream.index("kernel void "+kernel+"("):]
    text = text[:text.index("\n}")+2]
    idx = 4 if norm else 3
    text = text.replace("kernel void "+kernel, "kernel void late_"+kernel)
    text = text.replace(f"constant ResArgs &a [[buffer({idx})]]",
                        f"device const float4 *stats [[buffer({idx})]], constant ResArgs &a [[buffer({idx+1})]]")
    text = text.replace("part[24][6]" if norm else "part[24][5]", "part[24]")
    text = text.replace("float4 sum = simd_sum(", "if ((N)+1 == a.nsrc) { float4 sum = simd_sum(")
    text = text.replace("part[sg][N] = sum;", "part[sg] = sum; }")
    start = text.index("    threadgroup float rS[5];")
    end = text.index("        float e0," if norm else "        if (many) {", start)
    typ = "float2" if norm else "float4"
    prob = "float" if norm else "float3"
    cached = "float2(t.y,0.0f)" if norm else "float4(t.yzw,0.0f)"
    fresh = "float2(total.y,0.0f)" if norm else "float4(total.yzw,0.0f)"
    text = text[:start] + f"""
    threadgroup {typ} pS[5];
    threadgroup {prob} zS;
    if (tid == 0) {{
        float rS[5];
        {typ} eS[5];
        UNROLL for (uint n=0;n<4;n++) if (n+1<a.nsrc) {{
            float4 t = stats[n];
            rS[n]=t.x;
            eS[n]={cached};
        }}
        float4 total=0;
        UNROLL for (uint i=0;i<24;i++) total+=part[i];
        float r=1.0f/sqrt(total.x/H+EPS);
        rS[a.nsrc-1]=r;
        eS[a.nsrc-1]={fresh}*r;
""" + text[end:]
    assert "part[sg] = sum; }" in text and "float4 *stats" in text
    metal += "\n"+text+"\n"
(tmp/"wide.metal").write_text(metal)
