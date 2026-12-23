"""With a temperature and a seed, the text must not depend on how it was computed. Run under ixprobe:

    sample_same.py PROMPT MODEL.safetensors BUILD_DIR DFLASH2.safetensors

PROMPT: regular (so regular that a draw is mostly the best token), chat, or copy (a chat that repeats itself). One per run, for the heat.

The plain text of each prompt, temperature and seed against: other prompt steps, copy drafting, the neural drafter.
Checks of 4 to 8 tokens pick on another path than shorter ones (Engine.fullHeads), so the runs must contain some.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

COUNT = 128
name, model, build, drafter = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), sys.argv[4]
data = pathlib.Path(__file__).parent / "data"
bad = 0


def say(ok, text):
    global bad
    bad += not ok
    print("ok   " if ok else "FAIL ", text, flush=True)


def write(*options, **settings):
    """The tokens, and the speed line."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("IX_")} | settings
    r = subprocess.run([build / "ix", "generate", model, prompt, str(COUNT), *map(str, options)], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"ix failed: {r.stderr.strip()}")
    return list(map(int, r.stdout.split())), r.stderr.strip()


def width(note, kind):
    """Average tokens per check. If it is 4 or more, some check had at least 4."""
    m = re.search(rf"(\d+) {kind} steps kept \d+ of (\d+) guesses", note)
    return 1 + int(m[2]) / int(m[1]) if m else 0


folder = tempfile.TemporaryDirectory()
if name == "copy":
    prompt = pathlib.Path(folder.name) / "copy.ids"
    prompt.write_text(" ".join(map(str, json.loads((data / "chats.json").read_text())["copy"][0])))
else:
    prompt = data / {"regular": "prompt.ids", "chat": "chat.ids"}[name]
widest, texts = {"copy": 0, "neural": 0}, {}
best, _ = write(IX_DRAFT="0")
same, _ = write("--temp", 0, "--seed", 5, IX_DRAFT="0")
say(best == same and len(best) == COUNT, "temperature 0 is the text without the option")
for temp, seed in ((0.3, 1), (0.7, 2), (1.0, 3), (1.0, 4)):
    options = "--temp", temp, "--seed", seed
    plain, _ = write(*options, IX_DRAFT="0")
    texts[seed] = plain
    for run, settings in {"prompt steps of 29": dict(IX_DRAFT="0", IX_CHUNK="29"), "copy": {}, "neural": dict(IX_DRAFTER=drafter)}.items():
        ids, note = write(*options, **settings)
        at = next((i for i, (x, y) in enumerate(zip(plain, ids)) if x != y), None)
        say(ids == plain and len(ids) == COUNT, f"temperature {temp}, seed {seed}: {run}" + (f", first difference at {at}" if at is not None else ""))
        for kind in widest:
            widest[kind] = max(widest[kind], width(note, kind))
if name == "regular":
    print("      other seeds, other text:", texts[3] != texts[4])  # not required of this prompt
else:
    say(len({tuple(t) for t in (best, texts[2], texts[3], texts[4])}) == 4, "no drawing, and three seeds: four texts")
kind = {"regular": "copy", "chat": "neural", "copy": "copy"}[name]
say(widest[kind] >= 4, f"{kind} checks of 4 or more tokens were among them, {widest[kind]:.1f} on average in the widest run")
print(f"sample_same {name}:", f"{bad} wrong" if bad else "ok")
sys.exit(bad > 0)
