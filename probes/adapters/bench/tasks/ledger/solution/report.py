import sys
from ledger import balances
from load import load
def report(path):
    b = balances(load(path))
    return "\n".join(f"{n} {b[n]:.2f}" for n in sorted(b))
if __name__ == "__main__":
    print(report(sys.argv[1]))
