"""Candidate kernels for pair mode: patches the copy of Engine.swift that build.sh makes. Each sits behind Cut.on(name)."""
import sys

path = sys.argv[1]
s = open(path).read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)


# small/down.metal
sub('            if rows % 16 == 0, let step = pipes["gemm_step"]',
    '''            if Cut.on("down8"), rows == 64 {
                return group("gemm_step8", [weight(matrix), x, y], args, 8, by: 512, token: active.lowerBound)
            }
            if rows % 16 == 0, let step = pipes["gemm_step"]''')
open(path, "w").write(s)
