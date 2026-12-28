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
open(path, "w").write(s)
