"""Speed and kept guesses per kind of text, Instruct, temperature 0.

usage: run.py BUILD MODEL.safetensors DRAFTER.safetensors FOLDER [COUNT]     FOLDER holds chosen.json and ids/ (prompts.py)
Every prompt once with guessing (copy + neural). The first prompt of each category, direct, also once without.
Shuffled order, a rest between runs, starts only when scripts/budget.sh says go. Run it again to resume.
"""
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time

root = pathlib.Path(__file__).resolve().parents[2]
build, model, drafter, folder = sys.argv[1:5]
count, folder = sys.argv[5] if len(sys.argv) > 5 else "256", pathlib.Path(folder)
chosen = json.loads((folder / "chosen.json").read_text())
first = {}
for c in chosen:
    if c["mode"] == "direct":
        first.setdefault(c["category"], c)
jobs = [(c, True) for c in chosen] + [(c, False) for c in first.values()]
random.Random(20261223).shuffle(jobs)
raw = folder / "raw"
raw.mkdir(exist_ok=True)


def number(pattern, text, kind=int):
    m = re.search(pattern, text)
    return [kind(x) for x in m.groups()] if m else None


def battery():
    m = re.search(r"(\d+)%", subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout)
    return int(m[1]) if m else 100


for c, guessing in jobs:
    name = c["name"] + ("" if guessing else "-plain") + (f"-T{c['temp']}" if "temp" in c else "")
    draw = ["--temp", str(c["temp"]), "--seed", str(c["seed"])] if "temp" in c else []
    if (raw / f"{name}.json").exists():
        continue
    for attempt in range(3):
        while subprocess.run(["bash", root / "scripts/budget.sh"], capture_output=True).returncode:
            time.sleep(20)
        while battery() < 50:  # bursts draw more than the adapter gives
            print("battery low, waiting", flush=True)
            time.sleep(120)
        time.sleep(3)
        tag = f"cat-{name}"
        env = dict(os.environ, IX_STOP="200006", **({"IX_DRAFTER": drafter} if guessing else {"IX_DRAFT": "0"}))
        code = subprocess.run([root / "probes/harness/ixprobe", tag, "--repeat", "1", "--timeout", "60", "--max-wait", "600", "--lease", "cpu,gpu,mem", "--",
                               f"{build}/ix", "generate", model, folder / "ids" / f"{c['name']}.ids", count, *draw],
                              cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        at = root / "probes/results/clean" / tag
        out, meta = ((at / f"run-1.{x}").read_text() if (at / f"run-1.{x}").exists() else "" for x in ("out", "meta"))
        clean = code == 0 and "clean=1" in meta
        if clean:
            break
    speed = number(r"decode \d+ tokens: ([\d.]+) tok/s, ([\d.]+) ms wall, ([\d.]+) ms GPU", out, float)
    tokens = next((l for l in out.splitlines() if re.fullmatch(r"\d+( \d+)*", l)), "")
    written = number(r"decode (\d+) tokens", out)
    copied, neural = (number(rf"(\d+) {k} steps kept (\d+) of (\d+) guesses", out) or [0, 0, 0] for k in ("copy", "neural"))
    r = dict(c, ended=time.time(), guessing=guessing, clean=clean, attempts=attempt + 1, tokens=written and written[0], speed=speed, copied=copied, neural=neural, ids=tokens)
    (raw / f"{name}.json").write_text(json.dumps(r) + "\n")
    print(name, "clean" if clean else "DIRTY", r["tokens"], speed, copied, neural, flush=True)
print("ALL DONE")
