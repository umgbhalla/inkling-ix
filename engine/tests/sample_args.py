"""ix refuses a bad --temp or --seed before it loads anything.   python3 engine/tests/sample_args.py BUILD/ix"""
import subprocess
import sys

IDS = "/nonexistent/ids"  # good options get as far as this file
CASES = [
    ("--temp 0.7", None), ("--temp 1 --seed 4294967295", None), ("--seed 3 --temp 1", None), ("--temp 0", None), ("--temp 0 --seed 5", None),
    ("--temp 1e-37", None), ("--temp 1e37", None), ("", None),
    ("--temp", "needs a value"), ("--temp -1", "--temp must be"), ("--temp nan", "--temp must be"), ("--temp inf", "--temp must be"),
    ("--temp warm", "--temp must be"), ("--temp 1e-38", "too small or too large"), ("--temp 1e-60", "too small or too large"),
    ("--temp 1e39", "too small or too large"), ("--temp 3e38", "too small or too large"),
    ("--seed 3", "--seed needs --temp"), ("--temp 1 --seed -1", "--seed must be"), ("--temp 1 --seed 4294967296", "--seed must be"),
    ("--temp 1 --seed 1.5", "--seed must be"), ("--temp 1 --temp 2", "given twice"), ("--top-p 0.9", "unknown option"),
]
bad = 0
for options, error in CASES:
    for mode in (["generate", "none", IDS, "4"], ["chat", "none", "1", "0"]):  # a room of 1 is refused after the options
        r = subprocess.run([sys.argv[1], *mode, *options.split()], capture_output=True, text=True)
        want = error or ("cannot read token ids" if mode[0] == "generate" else "ROOM must be")
        if r.returncode != 2 or want not in r.stderr:
            bad += 1
            print(f"{mode[0]} {options!r}: wanted {want!r}, got exit {r.returncode}, {r.stderr.strip()!r}")
for mode in ("together", "profile", "state", "hidden", "trace", "features", "draft"):
    r = subprocess.run([sys.argv[1], mode, "none", IDS, "4", "--temp", "1"], capture_output=True, text=True)
    if r.returncode != 2 or "usage" not in r.stderr:
        bad += 1
        print(f"{mode} took --temp: {r.stderr.strip()!r}")
print("sample_args:", f"{bad} wrong" if bad else "ok")
sys.exit(bad > 0)
