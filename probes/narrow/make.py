"""Generate scratch-only Metal choices. All variants use the stock two-row mapping."""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
engine = root / "engine"
out = Path(sys.argv[1]).resolve()
src = Path(__file__).parent
base = "ce6ec7ed1cebb2513b9449ea2b5a255233fac947"
assert subprocess.check_output(
    ["git", "rev-parse", base + ":engine"], text=True
) == subprocess.check_output(["git", "rev-parse", "HEAD:engine"], text=True)
assert not subprocess.check_output(["git", "status", "--porcelain", "--", "engine"])
assert not out.is_relative_to(root)


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"source changed at {old!r}")
    return s.replace(old, new)


def between(s, start, end, new):
    i = s.index(start)
    j = s.index(end, i)
    return s[:i] + new + s[j:]


def exact_tiles(s):
    # Only armed after prefill. At most eight distinct users at each expert.
    # Class i handles exactly 4-i users. Each class occupies the existing tile span.
    s = between(
        s,
        "    uint left = users % 16",
        "    // Prefix within",
        """    uint4 mine = 0;
    if (users > 0) mine[4 - min(users,4u)]++;
    if (users > 4) mine[8 - users]++;

""",
    )
    s = between(
        s,
        "            uint width = split ?",
        "            uint end = k + 1",
        """            uint place = k % 4;
            uint take = min(4u, users - (k - place));
            uint job = first[4 - take] + uint(k >= 4 && take == 4);
            device Tile &t = tiles[job];
            if (place == 0) {
                t.expert = e;
                t.count = take;
            }
""",
    )
    s = replace(s, "k + 1 == users || place + 1 == width", "place + 1 == take")
    s = replace(s, "H / (c < 2 ? 16 : THIN_ROWS)", "H / THIN_ROWS")
    s = between(
        s,
        "    // The planner sends one or two",
        "\n}",
        """    thin_rows<USERS, NVFP4>(codes, scales, amax, denom, tile, x, y, a, fp8, group.x, tid, part);""",
    )
    for kind, m in [("nvfp4", "true"), ("mxfp8", "false")]:
        for u in (1, 3):
            s += f'\nEXPERT_TILE("expert_{kind}_{u}", expert_thin, {u}, {m}, uint)\n'
    return s


def fold(s):
    # Factor the exact power of two out of each E2M1 expansion. Keep the scale
    # multiply and chain order. Probe only, subject to state and route checks.
    helper = s[s.index("inline float2 e2m1_pair") : s.index("// (Q1, Q3, Q6)")]
    raw = helper.replace("e2m1_pair", "e2m1_small").replace(" * 0x1p14f", "")
    i = s.index("inline void thin_rows")
    a = s.index("    // Unrolling", i)
    b = s.index("    } else {", a)
    part = s[a:b].replace("e2m1_pair(", "e2m1_small(")
    part = replace(
        part,
        "float scale = fp8[s[r][i / 2]] * outer;",
        "float scale = (fp8[s[r][i / 2]] * outer) * 0x1p14f;",
    )
    return replace(s[:a] + part + s[b:], helper, helper + raw)


def shuffle(s):
    return between(
        s,
        "    UNROLL for (uint r = 0; r < R; r++) UNROLL for (uint t = 0; t < USERS; t++) part",
        "\n}\n\ntemplate <uint USERS, bool NVFP4>\nkernel void expert_thin",
        """    // Keep all 8 additions in the stock order. Every lane executes each shuffle.
    UNROLL for (uint r = 0; r < R; r++) UNROLL for (uint t = 0; t < USERS; t++) {
        float total = 0;
        UNROLL for (uint c = 0; c < 8; c++) {
            total += simd_shuffle(sum[r][t], ushort((tid & ~7u) + c));
        }
        if (lane == 0) {
            uint item = tile.item[t];
            y[item / 8 * a.stride + item % 8 * H + group * THIN_ROWS + mine + r] = bf(total);
        }
    }""",
    )


host = (engine / "Engine.swift").read_text()
host = replace(
    host, "    private func expert(_ nv:", "    var exactUsers = false\n    private func expert(_ nv:"
)
inject = """        profile?.add(perSlot ? "projection_down" : "projection_up")
        if exactUsers && active.count > 1 {
            precondition(active.count <= 8)
            for u in 1...min(4,active.count) {
                let i = 4 - u
                indirect("expert_\\(nv ? "nvfp4" : "mxfp8")_\\(u)",
                         [weight(name), weight(name + "_scale")] + extra + [at("tiles", (i + 3) % 4 * Self.tileSpan * Self.tileWords), x, y],
                         (UInt32(cols), UInt32(perSlot ? 1 : 0), UInt32(arena.size / 4)), at("grid", i * 3), by: 32)
            }
            return
        }"""
needle = "        enc.setBuffer(fp8Table, offset: 0, index: 8)"
host = replace(host, needle, needle + "\n" + inject)
(out / "ProbeEngine.swift").write_text(host + "\n" + (src / "Extras.swift").read_text())
(out / "CaptureDrafter.swift").write_text(
    (engine / "Drafter.swift").read_text() + "\n" + (src / "Capture.swift").read_text()
)
moe = (engine / "kernels/moe.metal").read_text()
for name, fn in (
    ("fold", fold),
    ("shuffle", shuffle),
    ("classes", exact_tiles),
    ("combined", lambda x: exact_tiles(fold(x))),
):
    (out / (name + ".metal")).write_text(fn(moe))
