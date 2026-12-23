"""Between the chat window and the engine: text on one side, token ids on the other. One JSON object per line, both ways.

The session file holds the exact ids that the model has read and written, so a chat that is opened again goes on with the same text.
Nothing is ever tokenised twice.

in   {"do": "send", "text": ...}   a new message        {"do": "more"}   goes on with an answer that was cut or stopped
     {"do": "stop"}                ends the answer      {"do": "undo"}   drops the last message and its answer
     {"do": "retry"}               another answer       {"do": "new"}    starts another session
     {"do": "open", "id": ...}     opens a session      {"do": "list"}   all sessions, newest first
     {"do": "set", "effort": ..., "temp": ...}          effort counts from the next session on
out  {"on": "engine", "state": "loading" | "ready"}     {"on": "session", "id", "messages", "used", "room", ...}
     {"on": "begin", "reading": n, "kept": n}           {"on": "text", "kind": "thinking" | "answer", "add": ...}
     {"on": "end", "why": "stop" | "stopped" | "count" | "room", "used", "tokens", "seconds"}
     {"on": "list", "sessions"}    {"on": "undone", "text"}    {"on": "raw", ...} for the debug view    {"on": "error", "text"}
"""
import argparse
import fcntl
import json
import os
import pathlib
import queue
import random
import sys
import threading
import time

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "engine"))
from chat import END, MODEL, STOP, SYSTEM, TEXT, THINKING, USER, Engine, new_seed  # noqa: E402

SLICE = 64  # tokens per request to the engine. An answer can be stopped between two of them
KINDS = {THINKING: "thinking", TEXT: "answer"}


talking = threading.Lock()


def say(on, **more):
    with talking:
        print(json.dumps({"on": on, **more}, ensure_ascii=False), flush=True)


class Session:
    """One file, only ever added to: {"add": ids}, {"keep": n} cuts back to n ids, {"title": text}. Its first line says where and when it began."""

    def __init__(self, folder, effort=None, name=None):
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.name = name or time.strftime("%Y%m%d-%H%M%S-") + f"{random.SystemRandom().randrange(16**4):04x}"
        self.path, self.ids, self.about, self.file = folder / f"{self.name}.jsonl", [], {}, None
        if name:
            self.read()
            self.hold()
        else:
            self.about = {"version": 1, "folder": os.getcwd(), "effort": effort}

    def read(self):
        for line in self.path.read_text().splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                continue  # the last line of a chat that was killed while it wrote
            self.ids += x.pop("add", [])
            if "keep" in x:
                del self.ids[x.pop("keep"):]
            self.about.update(x)

    def hold(self):
        """Opens the file and keeps other windows from writing to it."""
        fresh = not self.path.exists()
        self.file = os.fdopen(os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600), "a")
        fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if fresh:
            self.file.write(json.dumps(self.about) + "\n")
        elif not self.path.read_bytes().endswith(b"\n"):
            self.file.write("\n")

    def write(self, **line):
        if self.file is None:  # a chat without a message leaves no file
            self.hold()
        self.file.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.file.flush()

    def add(self, ids):
        self.ids += ids
        self.write(add=ids)

    def keep(self, count):
        del self.ids[count:]
        self.write(keep=count)

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


def parts(ids):
    """The messages in the text: [who, kind, body ids, whether its end is there]. A header without a body yet is left out."""
    out, who, kind, body = [], None, None, []
    for i in ids:
        if i == END:
            if kind is not None:
                out.append([who, kind, body, True])
            who, kind, body = None, None, []
        elif i == STOP:
            pass
        elif i in (SYSTEM, USER, MODEL) and kind is None:
            who = i
        elif kind is None and i >= 200000:
            kind = i
        else:
            body.append(i)
    if kind is not None and body:
        out.append([who, kind, body, False])
    return out


def closed(ids, decode):
    """An answer that was cut, ended the way the model ends one. A cut may fall inside a header or inside a character."""
    ids = list(ids)
    while ids and ids[-1] != STOP:
        start = max((k for k, i in enumerate(ids) if i >= 200000), default=-1) + 1
        while len(ids) > start and decode(ids[start:]).endswith("\ufffd"):
            ids.pop()
        if ids[-1] == END or len(ids) > start:
            break
        ids.pop()  # a header without a body
    asked = max((k for k, i in enumerate(ids) if i == USER), default=len(ids))
    if MODEL not in ids[asked:] or ids[-1] == STOP:  # nothing was answered yet, or it is whole
        return ids
    return ids + ([] if ids[-1] == END else [END]) + [STOP]


class Bridge:
    def __init__(self, a):
        self.a, self.tok = a, Tokenizer.from_file(str(a.model / "tokenizer.json"))
        self.tok.encode_special_tokens = True  # a message that spells out a control token stays plain text
        self.decode, self.engine, self.fed, self.open = self.tok.decode, None, [], False  # fed: the ids the engine holds
        self.stop, self.jobs = threading.Event(), queue.Queue()
        self.session = Session(a.sessions, a.effort)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    # The engine

    def start(self):
        say("engine", state="loading")
        t = self.a.temp
        flags = ["--temp", str(t), "--seed", str(self.a.seed if self.a.seed is not None else new_seed())] if t else []
        self.engine = Engine([self.a.build / "ix", "chat", self.a.model / "model-00001-of-00001.safetensors", self.a.room, STOP, *flags])
        self.engine.open(self.a.room)
        self.fed, self.open = [], True
        say("engine", state="ready", room=self.a.room)

    def answer(self, *seed):
        """Lets the model write behind the session's ids. Feeds only what the engine has not read yet."""
        s, begun, t0, most = self.session, len(self.session.ids), time.time(), self.a.most
        kept = len(self.fed)
        if self.open and s.ids[:kept] == self.fed and len(s.ids) > kept:
            new = s.ids[kept:]
        elif not self.open and s.ids == self.fed:
            new = []  # the engine stands in the middle of this very answer
        else:
            self.engine.send("reset", *seed)
            kept, new = 0, s.ids
        say("begin", reading=len(new), kept=kept)
        shown, first = Shown(self.decode, s.ids), None

        def show(ids):
            nonlocal first
            first = first or time.time()
            s.add(ids)
            shown.add(ids)
            say("raw", ids=ids)

        command = ["turn", min(SLICE, most), *new] if new else ["more", min(SLICE, most)]
        while True:
            end = self.engine.send(*command, show=show)
            if end[0] == "error":
                self.fed, self.open = [], True
                self.engine.send("reset")
                return say("error", text=" ".join(end[1:]))
            why, written = end[1], len(s.ids) - begun
            say("raw", engine=self.engine.said)
            if why != "count" or self.stop.is_set() or written >= most:
                break
            command = ["more", min(SLICE, most - written)]
        self.fed, self.open = list(s.ids), why == "stop"
        if why == "count" and self.stop.is_set():
            why = "stopped"
        s.write(end=why)
        now = time.time()
        say("end", why=why, used=len(s.ids), tokens=written, seconds=now - (first or now), waited=(first or now) - t0)

    # What the window asks for

    def show(self):
        s = self.session
        messages = [{"who": "you" if who == USER else "model", "kind": KINDS.get(kind, "other"), "text": self.decode(body).strip(), "whole": whole}
                    for who, kind, body, whole in parts(s.ids) if who != SYSTEM]
        say("session", id=s.name, messages=messages, used=len(s.ids), room=self.a.room, cut=bool(s.ids) and s.ids[-1] != STOP,
            effort=s.about.get("effort"), temp=self.a.temp, title=s.about.get("title", ""))

    def send(self, text):
        s = self.session
        if s.ids:
            whole = closed(s.ids, self.decode)
            if whole != s.ids:
                same = next((k for k, (x, y) in enumerate(zip(whole, s.ids)) if x != y), min(len(whole), len(s.ids)))
                s.keep(same)
                s.add(whole[same:])
        else:
            s.write(title=" ".join(text.split())[:80])
            s.add([SYSTEM, TEXT, *self.encode(f"Thinking effort level: {s.about['effort']}"), END])
        ids = [USER, TEXT, *self.encode(text), END]
        if len(s.ids) + len(ids) >= self.a.room:
            return say("error", text=f"This chat is full: {len(s.ids):,} of {self.a.room:,} tokens. /new starts another one.")
        s.add(ids)
        self.answer()

    def last(self):
        """Where the last message of the user starts."""
        return max((k for k, i in enumerate(self.session.ids) if i == USER), default=None)

    def do(self, job):
        what, s = job["do"], self.session
        if what == "send":
            self.send(job["text"])
        elif what == "more":
            if s.ids and s.ids[-1] != STOP:
                self.answer()
            else:
                say("error", text="There is no answer to go on with.")
        elif what in ("undo", "retry"):
            at = self.last()
            if at is None:
                return say("error", text="There is no message yet.")
            if what == "retry":
                if not self.a.temp:
                    return say("error", text="At temperature 0 the answer would be the same. Set /temp 0.7 first.")
                s.keep(s.ids.index(END, at) + 1)
                self.show()
                return self.answer(new_seed())
            text = self.decode(s.ids[at + 2:s.ids.index(END, at)])
            s.keep(at if USER in s.ids[:at] else 0)
            self.show()
            say("undone", text=text)
        elif what == "new":
            s.close()
            self.session = Session(self.a.sessions, self.a.effort)
            self.show()
        elif what == "open":
            self.load(job["id"])
        elif what == "set":
            if "effort" in job:
                self.a.effort = job["effort"]
                if not s.ids:
                    s.about["effort"] = job["effort"]
            if "temp" in job and job["temp"] != self.a.temp:
                self.a.temp = job["temp"]
                self.engine.close(now=True)
                self.start()
            self.show()
        else:
            say("error", text=f"unknown: {what}")

    def load(self, name):
        if name not in [x["id"] for x in sessions(self.a.sessions)]:
            return say("error", text=f"There is no session {name}.")
        if name != self.session.name:
            try:
                other = Session(self.a.sessions, name=name)
            except BlockingIOError:
                return say("error", text="That chat is open in another window.")
            self.session.close()
            self.session = other
        self.show()
        return True

    def listen(self):
        for line in sys.stdin:
            job = json.loads(line)
            if job["do"] == "stop":
                self.stop.set()
            elif job["do"] == "list":  # also while the engine loads or writes
                say("list", sessions=sessions(self.a.sessions))
            else:
                self.jobs.put(job)
        self.stop.set()
        self.jobs.put(None)

    def run(self):
        if self.a.last:
            here = [x["id"] for x in sessions(self.a.sessions) if x["folder"] == os.getcwd()]
            self.a.open = here[0] if here else None
            if not here:
                say("error", text="No chat in this folder yet, so this is a new one. /resume shows all chats.")
        if not (self.a.open and self.load(self.a.open)):
            self.show()  # exactly one session is announced: the window holds back messages until then
        threading.Thread(target=self.listen, daemon=True).start()
        try:
            self.start()
            while (job := self.jobs.get()) is not None:
                self.stop.clear()
                self.do(job)
        finally:
            if self.engine:
                self.engine.close(now=False)
            self.session.close()


class Shown:
    """Turns ids into pieces of text. Holds back half characters."""

    def __init__(self, decode, before):
        self.decode, tail = decode, []
        for i in reversed(before):
            if i in (END, STOP):
                break
            tail.append(i)
        self.kind, self.body, self.sent = None, [], 0
        for i in reversed(tail):  # goes on inside a message that was cut
            self.take(i)
        self.sent = len(self.text())

    def text(self):
        return self.decode(self.body).rstrip("\ufffd")

    def take(self, i):
        if i in (END, STOP):
            self.flush()
            self.kind, self.body, self.sent = None, [], 0
        elif self.kind is None:
            if i >= 200000 and i != MODEL:
                self.kind = i
        else:
            self.body.append(i)

    def flush(self):
        if self.kind is not None and len(text := self.text()) > self.sent:
            say("text", kind=KINDS.get(self.kind, "other"), add=text[self.sent:])
            self.sent = len(text)

    def add(self, ids):
        for i in ids:
            self.take(i)
        self.flush()


def sessions(folder):
    out = []
    for path in sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        about, count = {}, 0
        for line in path.read_text().splitlines():
            try:
                x = json.loads(line)
            except ValueError:
                continue
            count = x["keep"] if "keep" in x else count + len(x.pop("add", []))
            about.update(x)
        if count:
            out.append({"id": path.stem, "title": about.get("title", ""), "folder": about.get("folder"), "used": count, "at": path.stat().st_mtime})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--build", type=pathlib.Path, required=True)
    p.add_argument("--sessions", type=pathlib.Path, required=True)
    p.add_argument("--open")
    p.add_argument("--last", action="store_true", help="the newest session that began in this folder")
    p.add_argument("--effort", default="0.9")
    p.add_argument("--temp", type=float, default=0)
    p.add_argument("--seed", type=int)
    p.add_argument("--room", type=int, default=16384)
    p.add_argument("--most", type=int, default=4096)
    bridge = Bridge(p.parse_args())
    try:
        bridge.run()
    except SystemExit as e:  # the engine died: say why
        say("error", text=str(e), fatal=True)
        raise SystemExit(1)
