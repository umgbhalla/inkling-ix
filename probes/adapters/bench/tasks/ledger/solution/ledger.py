def balances(rows, until=None):
    total = {}
    for d, a, k, m in dict.fromkeys(rows):
        if k not in ("in", "out", "fee"): raise ValueError(k)
        if until and d > until: continue
        total[a] = total.get(a, 0) + (m if k == "in" else -m)
    return total
