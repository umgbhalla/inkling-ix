import csv
from decimal import Decimal
def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r or r[0].lstrip().startswith("#") or not "".join(r).strip(): continue
            d, a, k, m = (x.strip() for x in r)
            rows.append((d, a.lower(), k, Decimal(m.replace(",", ""))))
    return rows
