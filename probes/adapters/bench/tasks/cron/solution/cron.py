from datetime import datetime, timedelta
import re
def field(s, lo, hi):
    out = set()
    for p in s.split(","):
        m = re.fullmatch(r"(?:(\*)|(\d+)-(\d+)|(\d+))(?:/(\d+))?", p)
        if not m or (m[4] and m[5]): raise ValueError(p)
        a, b = (lo, hi) if m[1] else (int(m[2]), int(m[3])) if m[2] else (int(m[4]),) * 2
        st = int(m[5]) if m[5] else 1
        if not lo <= a <= b <= hi or st < 1: raise ValueError(p)
        out |= set(range(a, b + 1, st))
    return out
def next_run(spec, after):
    f = spec.split()
    if len(f) != 5: raise ValueError(spec)
    mi, h, d, mo, w = (field(x, a, b) for x, a, b in zip(f, (0, 0, 1, 1, 0), (59, 23, 31, 12, 7)))
    w = {x % 7 for x in w}
    either = f[2][0] != "*" and f[4][0] != "*"
    t = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    end = after + timedelta(days=366 * 8)
    while t < end:
        x, y = t.day in d, t.isoweekday() % 7 in w
        if t.month not in mo or not ((x or y) if either else (x and y)):
            t = t.replace(hour=0, minute=0) + timedelta(days=1); continue
        if t.hour not in h: t = t.replace(minute=0) + timedelta(hours=1); continue
        if t.minute not in mi: t += timedelta(minutes=1); continue
        return t
    raise ValueError("never")
