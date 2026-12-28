"""Keep main's exact convolution, query, and bias preparation in both arms."""
from pathlib import Path
import sys

src = Path("../../../engine/kernels/attention.metal").read_text()
begin = src.index("template <bool ApplyGate, uint Team>\nkernel void attention_one(")
end = src.index("    float4 qv4 =", begin)
decl = src.index("#define ATTENTION_ONE(", end)
aliases = src[decl:src.index('ATTENTION_ONE("attention_all"', decl)]
prefix = src[begin:end]
prefix = prefix[:prefix.index("    threadgroup float scoresS")] + prefix[prefix.index("    bool dyn"):]
kernel = prefix + Path("one.metal").read_text() + "\n" + aliases + """
ATTENTION_ONE("matrix_all", true, 32)
ATTENTION_ONE("matrix_ungated", false, 32)
#undef ATTENTION_ONE
"""
Path(sys.argv[1]).write_text(src + "\n" + kernel.replace("attention_one", "matrix_one"))

