"""With a temperature and a seed, the text must not depend on how it was computed. Run under ixprobe:

    sample_same.py MODEL.safetensors BUILD_DIR [DFLASH2.safetensors]

The plain text of each prompt, temperature and seed against: other prompt steps, copy drafting, the neural drafter.
Checks of 4 to 8 tokens pick on another path than shorter ones (Engine.fullHeads), so the runs must contain some.
"""
import os
import pathlib
import re
import subprocess
import sys

COUNT = 128
model, build, drafter = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None
data = pathlib.Path(__file__).parent / "data"
bad = 0


def say(ok, text):
    global bad
    bad += not ok
    print("ok   " if ok else "FAIL ", text, flush=True)


def write(prompt, *options, **settings):
    """The tokens, and the speed line."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("IX_")} | settings
    r = subprocess.run([build / "ix", "generate", model, data / prompt, str(COUNT), *map(str, options)], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ix failed: {r.stderr.strip()}")
    return list(map(int, r.stdout.split())), r.stderr.strip()


def width(note, kind):
    """Average tokens per check. If it is 4 or more, some check had at least 4."""
    m = re.search(rf"(\d+) {kind} steps kept \d+ of (\d+) guesses", note)
    return 1 + int(m[2]) / int(m[1]) if m else 0


widest = {"copy": 0, "neural": 0}
texts = {}
for prompt in ("prompt.ids", "chat.ids"):  # the first repeats itself
    best, _ = write(prompt, IX_DRAFT="0")
    same, _ = write(prompt, "--temp", 0, "--seed", 5, IX_DRAFT="0")
    say(best == same and len(best) == COUNT, f"{prompt}: temperature 0 is the text without the option")
    for temp, seed in ((0.3, 1), (0.7, 2), (1.0, 3), (1.0, 4)):
        options, name = ("--temp", temp, "--seed", seed), f"{prompt}, temperature {temp}, seed {seed}"
        plain, _ = write(prompt, *options, IX_DRAFT="0")
        texts[prompt, temp, seed] = plain
        runs = {"prompt steps of 29": dict(IX_DRAFT="0", IX_CHUNK="29"), "copy": {}}
        if drafter:
            runs["neural"] = dict(IX_DRAFTER=drafter)
        for run, settings in runs.items():
            ids, note = write(prompt, *options, **settings)
            at = next((i for i, (x, y) in enumerate(zip(plain, ids)) if x != y), None)
            say(ids == plain and len(ids) == COUNT, f"{name}: {run}" + (f", first difference at {at}" if at is not None else ""))
            for kind in widest:
                widest[kind] = max(widest[kind], width(note, kind))
    say(texts[prompt, 1.0, 3] != texts[prompt, 1.0, 4], f"{prompt}: another seed, another text")
say(widest["copy"] >= 4, f"copy checks of 4 to 8 tokens were among them, {widest['copy']:.1f} on average in the widest run")
if drafter:
    say(widest["neural"] >= 4, f"neural checks of 4 to 8 tokens were among them, {widest['neural']:.1f} on average in the widest run")
print("sample_same:", f"{bad} wrong" if bad else "ok")
sys.exit(bad > 0)
