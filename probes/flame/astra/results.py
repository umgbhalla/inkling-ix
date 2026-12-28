"""Read only complete and exact Cut pair receipts. Report both orders."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "results/clean"


def fields(line):
    return dict(field.split("=", 1) for field in line.split() if "=" in field)


def results(name):
    for path in sorted((root / f"FL-astra-{name}").glob("run-*.meta")):
        meta = fields(path.read_text().splitlines()[0])
        lines = path.with_suffix(".out").read_text().splitlines()
        if meta["clean"] != "1":
            print("Excluded", path, file=sys.stderr)
            continue
        pair, = [line for line in lines if line.startswith("PAIR ")]
        p = fields(pair)
        assert p["same_bits"] == "1" and p["width"] == "1"
        assert fields(lines[-1])["answer_kept"] == "1" and fields(lines[-1])["pos"] == "25"
        active = [fields(line) for line in lines if line.startswith("[M] active=")]
        assert all(a["scratch_visits"] == "48" and a["exact"] == "pass" for a in active)
        assert set(pair.split()[1].split(",")) == {a["active"] for a in active}
        print("|", name, "|", meta["run"], "|", " | ".join(p[k] for k in
              ["today_ms", "new_ms", "AB_saved", "BA_saved", "faster"]), "|")
        yield min(float(p["AB_saved"]), float(p["BA_saved"]))


print("| Variant | Run | Stock | Candidate | AB saved | BA saved | Faster |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for name in sys.argv[1:] or ["fold", "r2u3", "r2u4", "r2u6", "mx"]:
    orders = list(results(name))
    verdict = "PENDING" if len(orders) < 2 else "KEEP" if min(orders) >= 0.02 else "KILL"
    print(name, verdict, file=sys.stderr)
