# Ledger

`python3 report.py data.csv` prints one line per account, sorted by name: `NAME BALANCE`, the balance with two decimals.

- Rows: date, account, kind, amount. kind is `in`, `out` or `fee`. `out` and `fee` lower the balance.
- Amounts may have thousands separators (`1,250.50`, quoted in the file) and surrounding spaces. All sums are exact decimals, never floats.
- Account names are compared without regard to case and surrounding spaces, and are shown in lower case.
- A row whose date, account, kind and amount all equal an earlier row is a duplicate and counts once.
- Blank lines and lines starting with # are skipped. An unknown kind raises ValueError.
- `balances(rows, until=None)`: with `until` (YYYY-MM-DD) only rows up to and including that day count.
