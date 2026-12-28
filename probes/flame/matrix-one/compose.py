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


team = prefix[:prefix.rindex("    threadgroup_barrier")]
team = team.replace("bool ApplyGate, uint Team", "bool ApplyGate, uint Team, bool Global, bool MatrixValues")
team = team.replace("bool dyn = a.dynamic != 0;", "constexpr bool dyn = Global;")
team += Path("team.metal").read_text() + "\n"
team += aliases.replace("NAME, GATE, TEAM", "NAME, GATE, TEAM, GLOBAL, MATRIX").replace("<GATE, TEAM>", "<GATE, TEAM, GLOBAL, MATRIX>")
for value in ("scalar", "mma"):
    for gate in ("all", "ungated"):
        for area in ("local", "global"):
            for width in (8, 32):
                name = f"{value}_{gate}_{area}{width}"
                flags = f"{gate == 'all'}, {width}, {area == 'global'}, {value == 'mma'}".lower()
                team += f'ATTENTION_ONE("{name}", {flags})\n'
team += "#undef ATTENTION_ONE\n"
Path(sys.argv[1]).write_text(src + "\n" + kernel.replace("attention_one", "matrix_one")
                             + "\n" + team.replace("attention_one", "matrix_team"))
