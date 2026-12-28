"""Two engine builds against each other on the same prompts, plain and with the drafter. Tokens must be equal.

usage: bench.py OLD_BUILD NEW_BUILD MODEL DFLASH2 COUNT WAYS PROMPT.ids...     WAYS: plain, dflash2 or both, comma separated
The builds take turns, and the first one changes from prompt to prompt. One line per prompt and way:
name, way, prompt tokens, written tokens, tokens equal, tokens/s old, tokens/s new. Run through probes/harness/ixprobe.
"""
import os
import pathlib
import re
import subprocess
import sys
import time

old, new, model, drafter, count, ways, *prompts = sys.argv[1:]
WAYS = {"plain": {"IX_DRAFT": "0"}, "dflash2": {"IX_DRAFTER": drafter}}
turn = int(os.environ.get("FIRST", "0"))
for path in prompts:
    for way in ways.split(","):
        speed, ids = {}, {}
        for build in (old, new)[:: -1 if turn % 2 else 1]:
            env = {k: v for k, v in os.environ.items() if not k.startswith("IX_DRAFT")} | WAYS[way]
            r = subprocess.run([f"{build}/ix", "generate", model, path, count], env=env, capture_output=True, text=True, check=True)
            ids[build] = r.stdout.split()
            speed[build] = float(re.search(r"in [\d.]+ s \|.*?: ([\d.]+) tok/s", r.stderr).group(1))
            time.sleep(2.5)
        turn += 1
        print(pathlib.Path(path).stem, way, len(open(path).read().split()), len(ids[new]), "same" if ids[old] == ids[new] else "DIFFERENT",
              f"{speed[old]:.1f}", f"{speed[new]:.1f}", sep=",", flush=True)
