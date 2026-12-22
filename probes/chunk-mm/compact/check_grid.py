"""Check the dispatch used by the production source against the grid proof.

This is a narrow structural check. Keep unsupported source changes visible.
"""
from pathlib import Path
import re
import sys


def require_once(source, fragment):
    if source.count(fragment) != 1:
        raise ValueError(f"expected one occurrence of {fragment!r}")


def body(source, name):
    _, tail = source.split("kernel void " + name + "(")
    return tail.split("\n}", 1)[0]


def check(host, metal, baseline, original, active):
    # Grid.lean bounds the group ID at this chunk limit. The remaining
    # offset and cache calculations are the same text as the baseline.
    require_once(host, "static let window = 1024, chunk = 256")
    require_once(host, f'''if tokens >= 128 && pipes["attention_chunk_compact"] != nil {{
            return ("attention_chunk_compact", {active} * tokens)
        }}
        return ("attention_chunk", {original} * tokens)''')
    require_once(host, """let grid = attentionGrid(n)
            group(grid.kernel, attnRefs, SIMD4(UInt32(pos), span, UInt32(cap), window), grid.groups, by: 256, token: 0)""")
    require_once(metal, "template <uint Pitch>\nkernel void attention_chunk(")
    for name, pitch in [("attention_chunk", original), ("attention_chunk_compact", active)]:
        require_once(metal, f'template [[host_name("{name}")]] kernel void attention_chunk<{pitch}>(')

    before = body(baseline, "attention_chunk")
    after = body(metal, "attention_chunk")
    mapping = f"""uint g = group % {original};
    if (g >= {active}) return;
    uint t = group / {original}, off = t * a.stride;"""
    require_once(before, mapping)
    require_once(before, "uint kv = g, h0 = 3 * kv, h1 = h0 + 1, h2 = h0 + 2;")
    if len(re.findall(r"\bgroup\b", before)) != 3:
        raise ValueError("the original group ID has another use")
    if after != before.replace(mapping, mapping.replace(str(original), "Pitch")):
        raise ValueError("the change extends beyond the pitch")


def self_test(args):
    host, metal, baseline, original, active = args
    check(*args)
    for i, old, new in [
        (0, "tokens >= 128", "tokens > 128"),
        (0, "8 * tokens", "24 * tokens"),
        (1, "attention_chunk<8>", "attention_chunk<24>"),
        (1, "group / Pitch", "group / 24"),
        (1, "if (g >= 8)", "if (g >= 7)"),
        (1, "uint kv = g,", "uint kv = group,"),
        (1, "h2 = h0 + 2;", "h2 = h0 + 1;"),
    ]:
        mutant = [host, metal, baseline, original, active]
        mutant[i] = mutant[i].replace(old, new)
        try:
            check(*mutant)
        except ValueError:
            continue
        raise RuntimeError(f"accepted source change {old!r} to {new!r}")


if __name__ == "__main__":
    engine, baseline, report = map(Path, sys.argv[1:])
    lines = report.read_text().splitlines()
    for name in ("compress", "expand", "owner", "fits", "optimal"):
        if f"'PromptGrid.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]" not in lines:
            raise ValueError(f"missing theorem or unexpected axioms for {name}")
    marker, original, active = lines[-1].split()
    if marker != "grid" or int(active) * 3 != int(original):
        raise ValueError("unexpected proof output")
    self_test(((engine / "Engine.swift").read_text(), (engine / "kernels/attention.metal").read_text(),
               baseline.read_text(), original, active))
    print("Source matches the grid mapping. All altered fixtures rejected.")
