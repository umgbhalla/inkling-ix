"""bridge.py with a fake engine: no model and no GPU. Run: uv run --no-project --with tokenizers==0.23.1 python cli/test/bridge_test.py"""
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import bridge as b  # noqa: E402

box = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())  # given: only fills this folder, to try the window with it
# One token per byte, and the control tokens at the ids of the real model
alphabet = {ord(c): c for c in pre_tokenizers.ByteLevel.alphabet() if ord(c) < 256}
left = iter(sorted(c for c in pre_tokenizers.ByteLevel.alphabet() if ord(c) >= 256))
vocab = {alphabet.get(i) or next(left): i for i in range(256)}
special = {"<|user|>": b.USER, "<|model|>": b.MODEL, "<|system|>": b.SYSTEM, "<|text|>": b.TEXT, "<|stop|>": b.STOP, "<|thinking|>": b.THINKING, "<|end|>": b.END}
tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
saved = json.loads(tok.to_str())
saved["added_tokens"] = [dict(id=i, content=s, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True) for s, i in sorted(special.items(), key=lambda x: x[1])]
saved["model"]["vocab"].update(special)
(box / "tokenizer.json").write_text(json.dumps(saved))
(box / "ix").write_text(f"#!/bin/sh\nexec python3 {here / 'fake_ix.py'} \"$@\"\n")
(box / "ix").chmod(0o700)
if len(sys.argv) > 1:
    raise SystemExit


class Run:
    def __init__(self, *flags, chats="chats", slow=0):
        self.p = subprocess.Popen([sys.executable, here.parent / "bridge.py", "--model", box, "--build", box, "--sessions", box / chats, *map(str, flags)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=box, env={**os.environ, "FAKE_SLOW": str(slow)})

    def send(self, **job):
        print(json.dumps(job), file=self.p.stdin, flush=True)

    def until(self, *names):
        seen = []
        for line in self.p.stdout:
            seen.append(json.loads(line))
            if seen[-1]["on"] in names:
                return seen
        raise AssertionError(f"ended while waiting for {names}: {seen[-3:]}")

    def ask(self, text):
        self.send(do="send", text=text)
        return self.until("end", "error")

    def close(self):
        self.p.stdin.close()
        self.p.stdout.read()
        assert self.p.wait(10) == 0


def ids(name, chats="chats"):
    return b.Session(box / chats, name=name).ids


def said(events, kind="answer"):
    return "".join(e["add"] for e in events if e["on"] == "text" and e["kind"] == kind)


def session(events):
    return [e for e in events if e["on"] == "session"][-1]


# 1. two turns in one go
r = Run()
name = session(r.until("session"))["id"]
one = r.ask("hello <|end|> \u00e9")
assert one[-1]["why"] == "stop" and said(one).startswith("**") and "\U0001f600" in said(one) and "\ufffd" not in said(one)
assert said(one, "thinking").startswith("thinking ")
two = r.ask("again")
begin = [e for e in two if e["on"] == "begin"][0]
assert begin["kept"] > 0 and begin["reading"] == len(b"again") + 3, begin  # only the new message is read
r.close()
whole = ids(name)
assert whole.count(b.USER) == 2 and whole.count(b.STOP) == 2  # the control token that was typed stayed text
path = box / "chats" / f"{name}.jsonl"
assert stat.S_IMODE(path.stat().st_mode) == 0o600

# 2. the same two turns with a restart between them give the same ids
r = Run(chats="b")
n2 = session(r.until("session"))["id"]
r.ask("hello <|end|> \u00e9")
r.close()
r = Run("--last", chats="b")
again = session(r.until("session"))
assert again["id"] == n2 and [m["who"] for m in again["messages"]] == ["you", "model", "model"] and not again["cut"]
back = r.ask("again")
assert [e for e in back if e["on"] == "begin"][0]["kept"] == 0
r.close()
assert ids(n2, "b") == whole

# 3. stop, then go on: the same answer as without the stop
r = Run(chats="c", slow=0.02)
n3 = session(r.until("session"))["id"]
r.send(do="send", text="hello <|end|> \u00e9")
r.until("text")
r.send(do="stop")
end = r.until("end")[-1]
assert end["why"] == "stopped"
r.close()
cut = ids(n3, "c")
assert cut[-1] != b.STOP and whole[:len(cut)] == cut
r = Run("--open", n3, chats="c")
assert session(r.until("session"))["cut"]
r.send(do="more")
assert r.until("end", "error")[-1]["why"] == "stop"
r.close()
assert whole[:len(ids(n3, "c"))] == ids(n3, "c")

# 4. a new message behind a cut at every place of an answer: well formed, with nothing but the cut lost
decode = Tokenizer.from_file(str(box / "tokenizer.json")).decode
first = whole[:whole.index(b.STOP) + 1]
begin = first.index(b.USER)
begin = first.index(b.END, begin) + 1
for n in range(begin, len(first) + 1):
    x = b.closed(first[:n], decode)
    messages = b.parts(x)
    assert all(m[3] for m in messages) and x.count(b.END) == len(messages), n
    assert "\ufffd" not in "".join(decode(m[2]) for m in messages), n
    assert (x[-1] == b.STOP) == (b.MODEL in x), n
    assert (b.END, b.END) not in zip(x, x[1:]) and x[:len(x) - 2] == first[:len(x) - 2], n

# 5. stop, then another message
r = Run(chats="d", slow=0.02)
r.until("session")
r.send(do="send", text="hello")
r.until("text")
r.send(do="stop")
r.until("end")
assert r.ask("no, this")[-1]["why"] == "stop"
# 6. undo gives the message back, retry needs a temperature
r.send(do="undo")
assert r.until("undone", "error")[-1]["text"] == "no, this"
r.send(do="undo")
assert r.until("undone")[-1]["text"] == "hello"
r.send(do="undo")
r.until("error")
assert r.ask("hello")[-1]["why"] == "stop"
r.send(do="retry")
assert "temperature 0" in r.until("error", "end")[-1]["text"]
r.send(do="set", temp=0.7)
assert session(r.until("session"))["temp"] == 0.7
r.send(do="retry")
assert r.until("error", "end")[-1]["on"] == "end"
# 7. one chat, one window
r.send(do="new")
fresh = session(r.until("session"))["id"]
r.ask("mine")
other = Run("--open", fresh, chats="d")
assert "another window" in other.until("error")[-1]["text"]
other.close()
r.close()

# 8. a file that broke off in the middle of a line opens, and can be written to again
good = ids(name)
with path.open("a") as f:
    f.write('{"add": [1, 2')
assert ids(name) == good
r = Run("--open", name)
assert session(r.until("session"))["id"] == name
assert r.ask("third")[-1]["why"] == "stop"
r.close()
assert ids(name)[:len(good)] == good and ids(name).count(b.USER) == 3

# 9. a full chat
r = Run("--room", 512, chats="e")
r.until("session")
whys = [r.ask("x" * 60)[-1] for _ in range(5)]
assert whys[0]["why"] == "stop" and any(w.get("why") == "room" or "full" in w.get("text", "") for w in whys) and whys[-1]["on"] == "error", whys
r.send(do="list")
assert len(r.until("list")[-1]["sessions"]) == 1
r.close()
print("bridge: all checks passed")
