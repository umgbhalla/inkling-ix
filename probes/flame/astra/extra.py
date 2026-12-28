from pathlib import Path

moe = Path("../../../engine/kernels/moe.metal").read_text()
text = Path("expert.metal").read_text()
header, body = text.split("// EXPERT_SIGNATURE")
start = moe.index("inline float2 e2m1_pair(")
sig = moe.index("kernel void expert_nvfp4(")
header = header.replace("// E2M1_DECODE",moe[start:sig])
opening = moe[sig:moe.index("    uint out =",sig)]
for unroll in ("3","4","6"):
    header += opening.replace("expert_nvfp4","r2u"+unroll) + body.replace("UNROLL_FACTOR",unroll) + "\n"
header += moe[moe.index("inline float e4m3("):moe.index("// Round v to the nearest scaled")]
Path("build/extra.metal").write_text(header + Path("mx.metal").read_text())
