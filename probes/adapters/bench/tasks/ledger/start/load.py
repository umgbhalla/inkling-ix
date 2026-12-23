import csv


def load(path):
    rows = []
    with open(path) as f:
        for row in csv.reader(f):
            if not row:
                continue
            date, account, kind, amount = row
            rows.append((date, account, kind, float(amount.replace(",", "."))))
    return rows
