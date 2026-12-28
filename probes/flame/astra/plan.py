"""Use the original router including its tie-breaks, and tap its final IDs."""
from pathlib import Path
from subprocess import check_output

src = check_output(["git", "show", "98d5535:engine/kernels/moe.metal"], text=True)
route = src[src.index("inline void route_row"):src.index("kernel void route(")]
route = route.replace("void route_row", "void route_picks")
route = route.replace("uint lane) {", "uint lane, threadgroup uint *picks) {")
route = route.replace("ids[k] = winner;", "picks[k] = winner; ids[k] = winner;")
assert "picks[k] = winner;" in route
layout = src[src.index("struct Tile {"):src.index("// Group all (token, slot)")]
Path("build/plan.metal").write_text('#include "common.h"\n' + layout + route + Path("plan.metal").read_text())
