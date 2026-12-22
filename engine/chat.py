"""A conversation with Instruct. The engine stays open and keeps what it has read, so each turn sends only the new message.

Used by ix.py --chat when it gets no question. The line protocol is described in packets/D-CHAT-KEEP.md.
"""
import readline  # noqa: F401  arrow keys and history in input()
import string
import subprocess

SYSTEM, USER, MODEL, TEXT, THINKING, END, STOP = 200002, 200000, 200001, 200004, 200008, 200010, 200006  # tokenizer_config.json
HELP = "/more goes on with an answer that was cut, /reset starts a new chat, /exit or Ctrl-D ends."


class Engine:
    """The process `ix chat`. One command in, tokens out, then one line that says how it ended."""

    def __init__(self, command, env):
        self.process = subprocess.Popen(list(map(str, command)), env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.finish()

    def finish(self, show=None):
        """Reads up to the closing line, for example ["done", "stop", "187"]."""
        for line in self.process.stdout:
            word, *rest = line.split()
            if word != "+":
                return [word, *rest]
            show([int(i) for i in rest])
        raise SystemExit(f"the engine stopped, exit code {self.process.wait()}")

    def send(self, *words, show=None):
        try:
            print(*words, file=self.process.stdin, flush=True)
        except BrokenPipeError:
            pass  # finish() reports it
        return self.finish(show)

    def close(self):
        self.process.stdin.close()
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


def talk(command, env, encode, decode, effort, count):
    start = [SYSTEM, TEXT, *encode(f"Thinking effort level: {effort}"), END]
    engine, printer, state = Engine(command, env), Printer(decode), "new"
    print(HELP, end="\n\n")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            print()
            break
        if line == "/exit":
            break
        if line == "/reset":
            engine.send("reset")
            printer, state = Printer(decode), "new"
            print("New chat.\n")
            continue
        if line == "/more":
            if state != "count":
                print("There is no cut answer.\n")
                continue
            end = engine.send("more", count, show=printer)
        elif not line:
            continue
        elif line.startswith("/") and " " not in line and line[1:].isalpha():
            print(HELP + "\n")
            continue
        elif state in ("count", "room"):
            print("The last answer was cut. Use /more or /reset.\n" if state == "count" else "The chat is full. Use /reset.\n")
            continue
        else:
            ids = [*(start if state == "new" else []), USER, TEXT, *encode(line), END]
            end = engine.send("turn", count, *ids, show=printer)
        if end[0] == "error":  # nothing changed in the engine
            print("Refused:", *end[1:], end="\n\n")
            continue
        state = end[1]
        if state == "count":
            print(f"\n[cut after {count} tokens: /more goes on, /reset starts again]\n")
        elif state == "room":
            print("\n[the chat is full: /reset starts again]\n")
    engine.close()
