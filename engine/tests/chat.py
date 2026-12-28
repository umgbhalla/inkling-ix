"""A chat on kept caches writes what a full reread writes. Needs Instruct. Run under ixprobe:

    chat.py MODEL.safetensors BUILD_DIR [CHAT ...] [-- --temp T --seed S]        IX_DRAFTER, IX_DRAFT and IX_EXACT as for ix

Rereads are compared in every turn with IX_EXACT=1. Without it a reread adds up old answers in the order of prompts,
so only the first turn must be equal. The answer in pieces must be equal in both modes.

Every answer is written three times: as the next turn of an open chat, by a new process that reads the whole text at once,
and in pieces with `more`. Chats: data/chats.json (short, copy: repeats itself, wrap: past 1,280 tokens, far: past 4,096).
"""
import json
import os
import pathlib
import subprocess
import sys

STOP, ROOM, COUNT = 200006, 8192, 400
exact = os.environ.get("IX_EXACT") == "1"
given, options = sys.argv[1:], []
if "--" in given:
    given, options = given[:given.index("--")], given[given.index("--") + 1:]
drawing = "--temp" in options and float(options[options.index("--temp") + 1]) > 0
if drawing and "--seed" not in options:
    options += ["--seed", "0"]  # what ix takes by itself
model, build, names = given[0], pathlib.Path(given[1]), given[2:]
chats = json.loads((pathlib.Path(__file__).parent / "data/chats.json").read_text())
bad = 0


class Chat:
    def __init__(self, room=ROOM):
        self.p = subprocess.Popen([build / "ix", "chat", model, str(room), str(STOP), *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)
        assert self.p.stdout.readline() == f"ready {room}\n"

    def ask(self, *words):
        """Tokens written, and the last line."""
        self.p.stdin.write(" ".join(map(str, words)) + "\n")
        ids = []
        while (line := self.p.stdout.readline()).startswith("+ "):
            ids += map(int, line.split()[1:])
        return ids, line.strip()

    def close(self):
        self.p.stdin.close()
        room, *notes = self.p.stderr.read().splitlines()
        assert self.p.wait() == 0, notes
        return notes


def say(ok, text):
    global bad
    bad += not ok
    print("ok   " if ok else "FAIL ", text, flush=True)


for name in names or chats:
    kept, pieces, text = Chat(), Chat(), []
    for n, new in enumerate(chats[name], 1):
        a, end = kept.ask("turn", COUNT, *new)
        fresh = Chat(max(len(text) + len(new) + COUNT, 64))  # a room that just fits
        b, end_b = fresh.ask("turn", COUNT, *text, *new)
        fresh.close()
        c, end_c = pieces.ask("turn", 1, *new)
        # One token at a time, the stop token has never run when the next turn starts. Otherwise a step often ran it by chance.
        sizes = iter([1] * COUNT if name == "short" else [1, 2, 7, 30, COUNT])
        while end_c.startswith("done count") and len(c) < COUNT:
            more, end_c = pieces.ask("more", min(next(sizes), COUNT - len(c)))
            c += more
        if exact or n == 1:
            say(a == b and bool(a), f"{name}, turn {n}: {len(text)} tokens kept, {len(new)} new, {len(a)} written, {end}")
        else:
            print(f"      {name}, turn {n}: {'the same' if a == b else 'another text'} after a reread, both are valid without IX_EXACT=1")
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print("      first difference at", at, a[at:at + 5], b[at:at + 5])
        say(a == c and end == end_c, f"{name}, turn {n}: the same in pieces")
        text += new + a
        say(int(end.split()[-1]) == len(text), f"{name}, turn {n}: tokens used")
        if not end.startswith("done stop"):
            if drawing:  # a drawn answer can be long
                print(f"      {name}: answer {n} was cut, {len(chats[name]) - n} turns not run")
            else:
                say(n == len(chats[name]), f"{name}: every turn but the last must end by itself")
            break
    for n, note in enumerate(kept.close(), 1):
        print(f"      turn {n}:", note)
    pieces.close()

# Commands that must be refused, and a reset.
c, first = Chat(128), chats["short"][0]
bad_lines = ["", "turn", "turn 5", "turn 0 1", "turn 5 -1", "turn 5 200058", "turn x 1", "more 5", "more", "reset -1" if drawing else "reset 1", "turn 5 " + "1 " * 128]
say(all(c.ask(l)[1].startswith("error") for l in bad_lines), f"{len(bad_lines)} bad commands refused")
a, end = c.ask("turn", 4, *first)
say(end == f"done count {len(first) + 4}" and c.ask("turn", 5, 1)[1].startswith("error"), "no new turn after an answer that was cut")
say(c.ask("reset")[1] == "ready 128" and c.ask("turn", 4, *first) == (a, end), "the same answer after a reset")
c.ask("reset")
a, end = c.ask("turn", 500, *([1000] * 100))
say(end == "done room 128" or end.startswith("done stop"), f"a full chat says so: {end}")
c.close()

# A new seed for a new chat: the text is that of a process started with it.
if drawing:
    new, at, other = chats["short"][0], options.index("--seed") + 1, 12345
    kept, fresh = Chat(), None
    first, _ = kept.ask("turn", 60, *new)
    say(kept.ask("reset", other)[1] == f"ready {ROOM}", "reset SEED")
    a, _ = kept.ask("turn", 60, *new)
    say(kept.ask("reset")[1] == f"ready {ROOM}" and kept.ask("turn", 60, *new)[0] == a, "reset keeps the seed: the same answer again")
    say(kept.ask("reset", 2**32)[1].startswith("error"), "reset with a bad seed is an error")
    kept.close()
    options[at] = str(other)
    fresh = Chat()
    say(fresh.ask("turn", 60, *new)[0] == a, "after reset SEED: as if started with that seed")
    fresh.close()
    print("      another seed, another answer:", first != a)

sys.exit(bool(bad))
