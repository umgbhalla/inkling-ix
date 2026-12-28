"""Candidate kernels for pair mode: patches the copy of Engine.swift that build.sh makes. Each sits behind Cut.on(name)."""
import sys

path = sys.argv[1]
s = open(path).read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)


# Each pair uses the production kernels. Only enable a new schedule in the arms that request it.
# Frozen leave-outs must inject recorded IDs before planning, so keep route and plan separate there.
sub('if owners == nil, (2...8).contains(n), let router = pipes["route_short"]',
    'if !Cut.pinning, Cut.enabled("plan"), owners == nil, (2...8).contains(n), let router = pipes["route_short"]')
sub('if tokens <= 8, let pipe = pipes[team]',
    'if tokens <= (Cut.enabled("team3_24") ? 8 : 5), let pipe = pipes[team]')
sub('if rows == 64, let small = pipes["gemm_step8"]',
    'if Cut.enabled("down8"), rows == 64, let small = pipes["gemm_step8"]')
# In the numerical lab every KV visit needs room through the last complete matrix tile.
sub("kv = KVLayout(cap: cap)", "kv = KVLayout(cap: Cut.numerical ? (cap + 7) / 8 * 8 : cap)")
sub('let (kernel, threads) = team(base, rows: o.pos + 1 - first, groups: 24)',
    '''let (kernel, threads) = Cut.on("matrix")
                    ? (gateInput == nil ? "matrix_all" : "matrix_ungated", 1024)
                    : team(base, rows: o.pos + 1 - first, groups: 24)''')
sub('        if pipes["attention_chunk"] != nil {',
    '''        if Cut.on("matrix") {
            let args = (UInt32(pos), span, UInt32(cap), UInt32(isGlobal ? 0 : KVLayout.window), UInt32(n))
            group("attention_b2", attnRefs, args, 8 * ((3 * n + 7) / 8), by: 256, token: 0)
        } else if pipes["attention_chunk"] != nil {''')
open(path, "w").write(s)
