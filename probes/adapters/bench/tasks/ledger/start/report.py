import sys

from ledger import balances
from load import load


def report(path):
    b = balances(load(path))
    return "\n".join(f"{name} {b[name]}" for name in b)


if __name__ == "__main__":
    print(report(sys.argv[1]))
