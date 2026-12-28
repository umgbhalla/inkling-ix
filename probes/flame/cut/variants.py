"""Candidate schedules, each behind a switch so that one program can run both in pairs. Called by build.sh on its engine copy."""
import sys
p = sys.argv[1]
s = open(p).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)

# Example, now in the engine: Cut.on("gate-late") around the gate product of a check.
open(p, 'w').write(s)
