"""--effort must give the text of the official chat template, and refuse what the template refuses. Needs no GPU and no weights.

usage: uv run --with tokenizers==0.23.1 python engine/tests/chat_effort.py MODEL_DIR     (reads tokenizer.json only)
"""
import pathlib
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

model = pathlib.Path(sys.argv[1])
cli = pathlib.Path(__file__).parents[1] / "ix.py"
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
GOOD = {None: "0.9", "0": "0", "0.0": "0", "-0.0": "0", "0.7": "0.7", "0.90": "0.9", ".5": "0.5", "0.99": "0.99", "none": "0", "minimal": "0.1",
        "low": "0.2", "medium": "0.7", "high": "0.9", " high ": "0.9", "xhigh": "0.99", "max": "0.99"}
BAD = ["1", "1.0", "0.991", "-0.1", "nan", "inf", "", "High", "extreme"]
bad = 0
with tempfile.TemporaryDirectory() as d:
    fake, seen = pathlib.Path(d) / "ix", pathlib.Path(d) / "seen"
    fake.write_text(f'#!/bin/sh\ncp "$3" "{seen}"\n')  # stands in for the engine and keeps the prompt ids
    fake.chmod(0o755)

    def run(effort):
        seen.unlink(missing_ok=True)
        flag = [] if effort is None else [f"--effort={effort}"]
        r = subprocess.run([sys.executable, cli, "--chat", *flag, "--build", d, model, "Hi"], capture_output=True, text=True)
        return r.returncode, [int(i) for i in seen.read_text().split()] if seen.exists() else None

    for effort, text in GOOD.items():
        want = [200002, 200004, *tok.encode(f"Thinking effort level: {text}", add_special_tokens=False).ids, 200010,
                200000, 200004, *tok.encode("Hi", add_special_tokens=False).ids, 200010]
        if run(effort) != (0, want):
            bad += 1
            print("WRONG IDS", repr(effort))
    for effort in BAD:
        if run(effort) != (2, None):
            bad += 1
            print("ACCEPTED", repr(effort))
print(f"chat_effort: {len(GOOD) + len(BAD) - bad} of {len(GOOD) + len(BAD)} ok")
sys.exit(bad > 0)
