import copy
def same(a, b):
    if isinstance(a, bool) != isinstance(b, bool): return False
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    return a == b
def diff(a, b): return copy.deepcopy(list(walk(a, b, [])))
def walk(a, b, p):
    if same(a, b): return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b: yield {"op": "remove", "path": p + [k], "old": a[k]}
            else: yield from walk(a[k], b[k], p + [k])
        for k in b:
            if k not in a: yield {"op": "add", "path": p + [k], "value": b[k]}
    elif isinstance(a, list) and isinstance(b, list):
        s = 0
        while s < min(len(a), len(b)) and same(a[s], b[s]): s += 1
        e = 0
        while e < min(len(a), len(b)) - s and same(a[-1 - e], b[-1 - e]): e += 1
        x, y = a[s:len(a) - e], b[s:len(b) - e]
        n = min(len(x), len(y))
        for i in range(n): yield from walk(x[i], y[i], p + [s + i])
        for v in x[n:]: yield {"op": "remove", "path": p + [s + n], "old": v}
        for i, v in enumerate(y[n:]): yield {"op": "add", "path": p + [s + n + i], "value": v}
    else: yield {"op": "replace", "path": p, "old": a, "value": b}
def apply(a, ops):
    root = [copy.deepcopy(a)]
    for o in ops:
        c = root
        path = [0] + list(o["path"])
        def has(c, k): return k in c if isinstance(c, dict) else isinstance(c, list) and type(k) is int and 0 <= k < len(c)
        for k in path[:-1]:
            if not has(c, k): raise ValueError("path")
            c = c[k]
        k = path[-1]; v = copy.deepcopy(o.get("value"))
        if o["op"] == "add":
            if isinstance(c, dict) and k not in c: c[k] = v
            elif isinstance(c, list) and type(k) is int and 0 <= k <= len(c): c.insert(k, v)
            else: raise ValueError("add")
        else:
            if not has(c, k) or not same(c[k], o["old"]): raise ValueError("old")
            if o["op"] == "remove": del c[k]
            else: c[k] = v
    return root[0]
def invert(ops):
    out = []
    for o in reversed(ops):
        if o["op"] == "add": n = {"op": "remove", "path": o["path"], "old": o["value"]}
        elif o["op"] == "remove": n = {"op": "add", "path": o["path"], "value": o["old"]}
        else: n = {"op": "replace", "path": o["path"], "old": o["value"], "value": o["old"]}
        out.append(copy.deepcopy(n))
    return out
