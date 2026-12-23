"""Text in, text out: tokenises, calls ix, prints the continuation.

usage: ix.py [--build DIR] MODEL_DIR "prompt" [COUNT]                       Base: continues the text
       ix.py --chat [--effort 0.9] [--build DIR] MODEL_DIR "question" [COUNT]   Instruct: thinks, then answers
       ix.py --chat [--effort 0.9] [--room 16384] [--most 2048] [--build DIR] MODEL_DIR   Instruct: a conversation

--build is the folder with ix and its tables. Default: engine/build, with --chat engine/build-instruct.
Set IX_DRAFTER=DFLASH2.safetensors to turn on the neural drafter.
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

from chat import END, STOP, SYSTEM, TEXT, THINKING, USER, new_seed, talk

EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}  # chat_template.jinja


def effort(s):
    """The effort as chat_template.jinja writes it, so that the model reads the text it was trained on."""
    try:
        x = EFFORTS[s.strip()] if s.strip() in EFFORTS else float(s)
    except ValueError:
        x = -1.0
    if not 0 <= x <= 0.99:
        raise argparse.ArgumentTypeError(f"{s!r} is not a number from 0 to 0.99 or one of {', '.join(EFFORTS)}")
    return str(x) if x else "0"


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--chat", action="store_true")
p.add_argument("--effort", type=effort, default="0.9", help="how much Instruct thinks: 0 to 0.99, or none, minimal, low, medium, high, xhigh, max")
p.add_argument("--room", type=int, default=16384, help="most tokens in one conversation")
p.add_argument("--most", type=int, default=2048, help="most tokens in one answer of a conversation")
p.add_argument("--speed", action="store_true", help="show the speed after each answer of a conversation")
p.add_argument("--temp", type=float, help="0 picks the likeliest token, 1 draws from the model's own odds")
p.add_argument("--seed", type=int, help="0 to 4294967295. The same seed, text and temperature give the same answer")
p.add_argument("--build", type=pathlib.Path)
p.add_argument("model", type=pathlib.Path)
p.add_argument("prompt", nargs="?", help="with --chat and no question: a conversation")
p.add_argument("count", nargs="?", type=int)
a = p.parse_args()
if a.prompt is None and not a.chat:
    p.error("a prompt is needed without --chat")
if a.temp and not 0.01 <= a.temp <= 100:
    p.error("--temp must be 0, or 0.01 to 100")
if a.seed is not None and a.temp is None:
    p.error("--seed needs --temp")
if a.seed is not None and not 0 <= a.seed < 2**32:
    p.error("--seed must be 0 to 4294967295")
flags, reseed = [], bool(a.temp) and a.seed is None
if a.temp:
    if reseed:
        a.seed = new_seed()
        print(f"--seed {a.seed} repeats this", file=sys.stderr)
    flags = ["--temp", str(a.temp), "--seed", str(a.seed)]

tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
build = a.build or pathlib.Path(__file__).parent / ("build-instruct" if a.chat else "build")
weights = a.model / "model-00001-of-00001.safetensors"
if a.prompt is None:
    try:
        talk(build / "ix", weights, a.room, flags, encode, tok.decode, a.effort, a.most, a.speed, reseed)
    except KeyboardInterrupt:
        raise SystemExit(130)
    raise SystemExit
ids, env = encode(a.prompt), dict(os.environ)
if a.chat:  # the model's chat_template.jinja for one question
    ids = [SYSTEM, TEXT, *encode(f"Thinking effort level: {a.effort}"), END, USER, TEXT, *ids, END]
    env["IX_STOP"] = str(STOP)
with tempfile.NamedTemporaryFile("w", suffix=".ids") as f:
    f.write(" ".join(map(str, ids)))
    f.flush()
    out = subprocess.run([build / "ix", "generate", weights, f.name, str(a.count or (2048 if a.chat else 32)), *flags],
                         stdout=subprocess.PIPE, text=True, check=True, env=env).stdout
new = [int(i) for i in out.split()]
if a.chat:
    message = []
    for i in new + [END]:
        if i in (END, STOP):
            if message:
                print("[thinking]" if THINKING in message[:2] else "[answer]", tok.decode(message).strip(), sep="\n", end="\n\n")
            message = []
        else:
            message.append(i)
else:
    print(a.prompt + tok.decode(new))
