"""Make single edits to actual disassembly. Each edit must be detected."""
from pathlib import Path
import re
import sys

from check import compare


def changed(text, pattern, replacement):
    result, count = re.subn(pattern, replacement, text, count=1)
    if count != 1 or result == text:
        raise RuntimeError(f"missing test fixture {pattern}")
    return result


def test(base, current):
    compare(base, current)
    cases = [
        ("legacy", "urem i32 %9, 24", "urem i32 %9, 23"),
        ("legacy", "icmp ugt i32 %13, 7", "icmp ugt i32 %13, 8"),
        ("legacy", "udiv i32 %9, 24", "udiv i32 %9, 8"),
        ("compact", "and i32 %9, 7", "and i32 %9, 3"),
        ("compact", "lshr i32 %9, 3", "ashr i32 %9, 3"),
        ("compact", "shl nuw nsw i32 %13, 5", "shl nuw nsw i32 %13, 4"),
        ("compact", r"shl i32 (%\d+), 8", r"shl i32 \1, 7"),
        ("compact", r"add i32 (%\d+), %11", r"add i32 \1, %10"),
        ("compact", "fadd float", "fsub float"),
        ("compact", "store float", "store volatile float"),
        ("compact", r"@air\.wg\.barrier\(i32 3,", "@air.wg.barrier(i32 2,"),
        ("compact", r"br i1 %\d+,", "br i1 false,"),
        ("compact", r"getelementptr inbounds", "getelementptr"),
        ("module", "air.compile.fast_math_disable", "air.compile.fast_math_enable"),
        ("module", 'i32 9, !"air.threadgroup_position_in_grid"', 'i32 9, !"air.thread_position_in_grid"'),
        ("module", "%struct.AttnChunkArgs = type", "%struct.AttnChunkArgs = opaque"),
    ]
    # Require the exact choice of optional vs mandatory fusion in a pair.
    # Changing that choice is a different arithmetic experiment.
    if "@air.fma.v4f32(" in current:
        cases.append(("compact", r"@air\.fma\.v4f32\(", "@llvm.fmuladd.v4f32("))
    else:
        cases.append(("compact", r"@llvm\.fmuladd\.v4f32\(", "@air.fma.v4f32("))
    cases.append(("compact", r"local_unnamed_addr #\d+ \{", "local_unnamed_addr #999 {"))
    for scope, pattern, replacement in cases:
        if scope == "module":
            mutant = changed(current, pattern, replacement)
        else:
            entry = "attention_chunk" + ("_compact" if scope == "compact" else "")
            match = re.search(rf"^define [^\n]*@{entry}\(.*?^}}", current, flags=re.M | re.S)
            body = changed(match[0], pattern, replacement)
            mutant = current[:match.start()] + body + current[match.end():]
        try:
            compare(base, mutant)
        except ValueError:
            continue
        raise RuntimeError(f"missed {scope} mutation {pattern}")
    print(f"Rejected {len(cases)} altered disassemblies [M].")


if __name__ == "__main__":
    test(*(Path(path).read_text() for path in sys.argv[1:]))
