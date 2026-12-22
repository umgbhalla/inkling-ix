"""Speed of plain writing, copy drafting, and copy drafting with DFlash2, on the same prompts. Tokens must be equal.

usage: run.py BUILD_DIR MODEL.safetensors DFLASH2.safetensors COUNT PROMPT.ids...     COUNT 0: whole answers, at most 3,000 tokens
FIRST=1 or 2 starts with another way. Prints one line per prompt: name, prompt tokens, written tokens, tokens equal, tokens/s of the three ways, whole-request
tokens/s of the three ways (with reading the prompt, without loading the model).
"""
import os
import pathlib
import re
import subprocess
import sys
import time

build, model, drafter, count, *prompts = sys.argv[1:]
WAYS = {"plain": {"IX_DRAFT": "0"}, "copy": {}, "dflash2": {"IX_DRAFTER": drafter}}
for n, path in enumerate(prompts):
    speed, request, ids, order = {}, {}, {}, list(WAYS)
    first = (n + int(os.environ.get("FIRST", "0"))) % 3
    for way in order[first:] + order[:first]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("IX_DRAFT")} | WAYS[way]
        if count == "0":
            env["IX_STOP"] = "200006"
        r = subprocess.run([f"{build}/ix", "generate", model, path, count if count != "0" else "3000"], env=env, capture_output=True, text=True, check=True)
        ids[way] = r.stdout.split()
        read, rate = re.search(r"in ([\d.]+) s \|.*?: ([\d.]+) tok/s", r.stderr).groups()
        speed[way] = float(rate)
        request[way] = len(ids[way]) / (float(read) + (len(ids[way]) - 1) / float(rate))
        time.sleep(1.5 if count != "0" else 25)
    same = ids["plain"] == ids["copy"] == ids["dflash2"]
    print(pathlib.Path(path).stem, len(open(path).read().split()), len(ids["plain"]), "same" if same else "DIFFERENT",
          *(f"{speed[w]:.1f}" for w in WAYS), *(f"{request[w]:.1f}" for w in WAYS), sep=",", flush=True)
