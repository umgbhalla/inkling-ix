"""A conversation with Instruct. The engine stays open and keeps what it has read, so each turn sends only the new message.

Used by ix.py --chat when it gets no question. The line protocol is described in packets/D-CHAT-KEEP.md.
"""
import random
import string
import subprocess
import sys
import tempfile

SYSTEM, USER, MODEL, TEXT, THINKING, END, STOP = 200002, 200000, 200001, 200004, 200008, 200010, 200006  # tokenizer_config.json
HELP = """/more   goes on with an answer that was cut
/paste  takes a message of several lines, up to a line with only /end
/reset  starts a new chat
/exit   or Ctrl-D ends. Ctrl-C drops the line you are typing. While an answer is written it ends the chat."""


class Engine:
    """The process `ix chat`. One command in, tokens out, then one line that says how it ended."""

    def __init__(self, command):
        # The engine's stderr: speed lines, or why it failed. Opened twice, since a file shared with the engine shares its position too.
        file = tempfile.NamedTemporaryFile("w")
        self.notes, self.said = open(file.name, errors="replace"), ""
        # its own session: Ctrl-C at the prompt must not reach the engine
        self.process = subprocess.Popen(list(map(str, command)), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=file,
                                        start_new_session=True)

    def open(self, room):
        end = self.finish()
        if end != ["ready", str(room)]:
            raise SystemExit("the engine did not start: " + " ".join(end))

    def finish(self, show=None):
        """Reads up to the closing line, for example ["done", "stop", "187"]."""
        for line in self.process.stdout:
            word, *rest = line.split()
            if word != "+":
                self.said = self.notes.read().strip()  # written before the closing line
                return [word, *rest]
            show([int(i) for i in rest])
        code = self.process.wait()
        raise SystemExit(f"{self.notes.read().strip()}\nthe engine stopped, exit code {code}")

    def send(self, *words, show=None):
        try:
            print(*words, file=self.process.stdin, flush=True)
        except BrokenPipeError:
            pass  # finish() reports it
        return self.finish(show)

    def close(self, now):
        """End of input ends the engine. now: also in the middle of an answer."""
        if now:
            self.process.kill()
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Printer:
    """Prints an answer while it is written. Holds back half characters and spaces that may turn out to be the end."""

    def __init__(self, decode):
        self.decode, self.kind, self.body, self.shown = decode, None, [], 0

    def __call__(self, ids):
        for i in ids:
            if i in (END, STOP):
                self.show(last=True)
                self.kind, self.body, self.shown = None, [], 0
            elif self.kind is None:
                if i >= 200000 and i != MODEL:  # a message is: who, what kind, text, end
                    self.kind = i
                    print({THINKING: "[thinking]", TEXT: "[answer]"}.get(i, "[other]"))
            else:
                self.body.append(i)
        self.show()

    def show(self, last=False):
        if self.kind is None:
            return
        text = self.decode(self.body).lstrip()
        text = text.rstrip() if last else text.rstrip(string.whitespace + "\ufffd")
        print(text[self.shown:], end="\n\n" if last else "", flush=True)
        self.shown = max(self.shown, len(text))


def message():
    """One message as typed, or a command. Ctrl-C drops what was typed so far, Ctrl-D is /exit."""
    while True:
        try:
            line = input("> ")
            if line.strip() == "/paste":
                lines = []
                while (line := input()).strip() != "/end":
                    lines.append(line)
                return None, "\n".join(lines)
            if line.strip() in ("/more", "/reset", "/exit", "/help"):
                return line.strip(), None
            return None, line
        except KeyboardInterrupt:
            print()
        except EOFError:
            print()
            return "/exit", None


def new_seed():
    return random.SystemRandom().randrange(2**32)


def talk(program, weights, room, flags, encode, decode, effort, count, speed, reseed):
    try:
        import readline  # noqa: F401  arrow keys and history in input()
    except ImportError:
        pass
    engine, now = Engine([program, "chat", weights, room, STOP, *flags]), True
    try:
        engine.open(room)
        turns(engine, encode, decode, effort, count, speed, reseed)
        now = False
    finally:
        engine.close(now)


def turns(engine, encode, decode, effort, count, speed, reseed):
    """reseed: each new chat gets a new seed, or the same question would get the same answer again."""
    start = [SYSTEM, TEXT, *encode(f"Thinking effort level: {effort}"), END]
    printer, state = Printer(decode), "new"
    print(HELP, end="\n\n")
    while True:
        command, text = message()
        if command == "/exit":
            return
        if command == "/help":
            print(HELP, end="\n\n")
            continue
        if command == "/reset":
            seed = [new_seed()] if reseed else []
            end = engine.send("reset", *seed)
        elif command == "/more":
            if state != "count":
                print("There is no cut answer.\n")
                continue
            end = engine.send("more", count, show=printer)
        elif not text.strip():
            continue
        elif state in ("count", "room"):
            print("The last answer was cut. Use /more or /reset.\n" if state == "count" else "The chat is full. Use /reset.\n")
            continue
        else:
            ids = [*(start if state == "new" else []), USER, TEXT, *encode(text), END]
            end = engine.send("turn", count, *ids, show=printer)
        if end[0] == "error":  # nothing changed in the engine
            print("Refused:", *end[1:], end="\n\n")
        elif end[0] == "ready":
            printer, state = Printer(decode), "new"
            print("New chat.\n")
            if seed:
                print(f"--seed {seed[0]} repeats this", file=sys.stderr)
        else:
            state = end[1]
            if state == "count":
                print(f"\n[cut after {count} tokens: /more goes on, /reset starts again]\n")
            elif state == "room":
                print("\n[the chat is full: /reset starts again]\n")
            if speed:
                print(engine.said, file=sys.stderr)
