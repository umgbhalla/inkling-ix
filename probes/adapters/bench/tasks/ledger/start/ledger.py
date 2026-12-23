def unique(rows, seen=set()):
    out = []
    for r in rows:
        if r[:3] in seen:
            continue
        seen.add(r[:3])
        out.append(r)
    return out


def balances(rows, until=None):
    total = {}
    for date, account, kind, amount in unique(rows):
        if until and date >= until:
            break
        sign = 1 if kind == "in" else -1
        total[account] = total.get(account, 0) + sign * amount
    return total
