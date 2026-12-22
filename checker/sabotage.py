"""The checker must reject broken kernels. Each case edits the IR of a good kernel and expects a complaint.

    python3 checker/sabotage.py engine/build/dense.air
"""
import re, sys
from air import Module, Fault, disassemble, forget
from dense import check

def body(text, name, old, new, count=1):
    m = re.search(r"^define [^\n]*@" + name + r"\(.*?^\}", text, re.M | re.S)
    part = m[0]
    if not re.search(old, part): raise SystemExit(f"nothing to break in {name}: {old}")
    return text[:m.start()] + re.sub(old, new, part, count=count) + text[m.end():]

CASES = [
    ("other sum order: the chains are folded from the last to the first", "gemm_prompt8",
     r"%113 = getelementptr (.*) i64 %112,", r"%rev = sub i64 15, %112\n  %113 = getelementptr \1 i64 %rev,"),
    ("fused multiply-add split in two roundings", "gemm_thin4",
     r"(%\d+) = tail call float @air\.fma\.f32\(float (%\d+), float (%\d+), float (%\d+)\)", r"%sp = fmul float \2, \3\n  \1 = fadd float %sp, \4"),
    ("a missing barrier", "gemm_prompt8", r"  tail call void @air\.wg\.barrier\(.*\n", ""),
    ("rounding bias off by one", "gemm_prompt8", r", 32767", ", 32768"),
    ("weights of the next column", "gemm_prompt8", r"(getelementptr inbounds bfloat, bfloat addrspace\(1\)\* )%0, i64 %16", r"\1%0, i64 1"),
    ("fast-math allowed on one add", "gemm_prompt8", r"= fadd <2 x float>", "= fadd fast <2 x float>"),
]

text, missed = disassemble(sys.argv[1]), 0
for what, name, old, new in CASES:
    forget()
    try: why = check(Module(body(text, name, old, new)), name, 512, 1, (0, 0), {})
    except Fault as e: why = str(e)
    print(f"{'rejected' if why else 'MISSED'}: {what}" + (f"\n    {why.splitlines()[0][:150]}" if why else ""))
    missed += not why
sys.exit(missed)
