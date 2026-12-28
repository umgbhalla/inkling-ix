from pathlib import Path
import json
import re
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
categories = {json.loads(line)["category"] for line in Path("probes/categories/runs.jsonl").read_text().splitlines()}
assert len(categories) == 24
for name in sorted(categories):
    folder = Path("probes/results/clean") / ("FL-gen-" + name)
    lines = (folder / "run-1.out").read_text().splitlines()
    ids, = [row for row in lines if re.fullmatch(r"\d+( \d+){127}", row)]
    path = out / (name + ".ids")
    if path.exists():
        assert path.read_text() == ids + "\n"
    else:
        path.write_text(ids + "\n")
print("[M] texts", len(categories), "tokens per text", len(ids.split()))
