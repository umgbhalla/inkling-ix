"""The conversation of ix.py --chat against a fake engine that follows packets/D-CHAT-KEEP.md. Needs no GPU and no weights.

usage: uv run --with tokenizers==0.23.1 python engine/tests/chat_talk.py MODEL_DIR     (reads tokenizer.json only)
"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

signal.signal(signal.SIGINT, signal.default_int_handler)  # a shell starts background jobs with Ctrl-C ignored, and children inherit that
model = pathlib.Path(sys.argv[1])
cli = pathlib.Path(__file__).parents[1] / "ix.py"
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
SYSTEM, USER, MODEL, TEXT, THINKING, END, STOP = 200002, 200000, 200001, 200004, 200008, 200010, 200006
FAKE = """#!{python}
import json, os, sys, time
replies = json.load(open({replies!r}))
log = open({log!r}, "w")
print(*sys.argv[1:], file=log, flush=True)
print(replies.pop(0)[0][5:] if replies and replies[0][0].startswith("open ") else "ready " + sys.argv[3], flush=True)
for line in sys.stdin:
    print(line.strip(), file=log, flush=True)
    if line.split()[0] == "reset" and not (replies and replies[0][0].startswith("error")):
        print("ready", sys.argv[3], flush=True)
        continue
    if not replies:
        print("out of paper", file=sys.stderr)
        sys.exit(3)
    print("speed", len(replies), file=sys.stderr, flush=True)
    reply = replies.pop(0)
    print(*[x for x in reply if x != "hang"], sep="\\n", flush=True)
    if "hang" in reply:
        print("pid", os.getpid(), file=log, flush=True)
        time.sleep(60)
"""


def plus(ids, size=1):
    return ["+ " + " ".join(map(str, ids[i:i + size])) for i in range(0, len(ids), size)]


def say(thinking, answer):
    return [MODEL, THINKING, *encode(thinking), END, MODEL, TEXT, *encode(answer), END, STOP]


def user(text):
    return [USER, TEXT, *encode(text), END]


def turn(count, ids):
    return " ".join(map(str, ["turn", count, *ids]))


def run(lines, replies, *flags, interrupt=None):
    """What the engine was sent, what the user saw, and the exit code. interrupt: Ctrl-C once this text has been seen, then the lines."""
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "replies").write_text(json.dumps(replies))
        (d / "ix").write_text(FAKE.format(python=sys.executable, replies=str(d / "replies"), log=str(d / "log")))
        (d / "ix").chmod(0o755)
        command, text = [sys.executable, cli, "--chat", *flags, "--build", d, model], "".join(x + "\n" for x in lines)
        if interrupt is None:
            r = subprocess.run(command, input=text, capture_output=True, text=True, timeout=60)
            run.stderr = r.stderr
            return (d / "log").read_text().splitlines(), r.stdout, r.returncode
        first, marker = interrupt
        r = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        r.stdin.write(first.encode())
        r.stdin.flush()
        seen = b""
        while not seen.endswith(marker.encode()):
            byte = r.stdout.read(1)
            assert byte, seen
            seen += byte
        os.killpg(r.pid, signal.SIGINT)  # what a terminal does
        rest, _ = r.communicate(text.encode(), timeout=60)
        return (d / "log").read_text().splitlines(), (seen + rest).decode(), r.returncode


start = [SYSTEM, TEXT, *encode("Thinking effort level: 0.9"), END]
hard = "café 😀 中文 👩‍👩‍👧 𒀀𓀀 end"
assert any(tok.decode(encode(hard)[:n]).endswith("\ufffd") for n in range(len(encode(hard)))), "no character of this text is split over tokens"
a1, a2 = say("Let me see.\n\nYes. \n", hard + "\n\n"), say("Again.", "Two.")  # spaces at the end must not be printed
done = ["done stop 99"]
bad = total = 0


def check(name, ok):
    global bad, total
    total += 1
    if not ok:
        bad += 1
        print("FAILED", name)


for size in (1, 2, 7, 1000):
    sent, seen, code = run(["Hi 😀", "", "And then?"], [plus(a1, size) + done, plus(a2, size) + done])
    check(f"only the new message is sent, {size}", sent[1:] == [turn(2048, start + user("Hi 😀")), turn(2048, user("And then?"))])
    check(f"text whole, {size}", f"[thinking]\nLet me see.\n\nYes.\n\n[answer]\n{hard}\n\n" in seen and "[thinking]\nAgain.\n\n[answer]\nTwo.\n\n" in seen)
    check(f"no half characters, {size}", "\ufffd" not in seen and code == 0)
check("command line", sent[0] == f"chat {model / 'model-00001-of-00001.safetensors'} 16384 {STOP}")

sent, seen, code = run(["Hi"], [plus(a1) + done], "--room", "500", "--effort", "low")
check("room and effort", sent[0].split()[-2:] == ["500", str(STOP)] and sent[1] == turn(2048, [SYSTEM, TEXT, *encode("Thinking effort level: 0.2"), END, *user("Hi")]))

# every place an answer can be cut, all in one process: loading the tokenizer is the slow part
cuts = range(1, len(a1))
sent, seen, code = run(["/more"] + ["Hi", "Not now", "/more", "/more"] * len(cuts),
                       [r for cut in cuts for r in (plus(a1[:cut]) + ["done count 9"], plus(a1[cut:]) + done)])
want = [x for cut in cuts for x in (turn(2048, (start if cut == 1 else []) + user("Hi")), "more 2048")]
glued = seen.replace("\n[cut after 2048 tokens: /more goes on, /reset starts again]\n\n> The last answer was cut. Use /more or /reset.\n\n> ", "")
whole = f"[thinking]\nLet me see.\n\nYes.\n\n[answer]\n{hard}\n\n> There is no cut answer.\n\n> "
check("cut anywhere", sent[1:] == want and code == 0 and glued.count(whole) == len(cuts) and "\ufffd" not in seen)

sent, seen, code = run(["Hi", "/more", "More?", "/reset", "Hello"], [plus(a1[:9]) + ["done room 500"], plus(a2) + done])
check("full chat: only reset", sent[1:] == [turn(2048, start + user("Hi")), "reset", turn(2048, start + user("Hello"))])
check("nothing left over after reset", seen.endswith("New chat.\n\n> [thinking]\nAgain.\n\n[answer]\nTwo.\n\n> \n"))

sent, seen, code = run(["Hi", "Shorter"], [["error too long"], plus(a2) + done])
check("a refused first turn sends the start again", sent[1:] == [turn(2048, start + user("Hi")), turn(2048, start + user("Shorter"))] and "Refused: too long" in seen)

sent, seen, code = run(["Hi", " /help ", "/tmp", "/exit", "never"], [plus(a1) + done, plus(a2) + done])
check("commands, and a question that looks like one", sent[1:] == [turn(2048, start + user("Hi")), turn(2048, user("/tmp"))] and code == 0)

sent, seen, code = run(["    return x    "], [plus(a1) + done])
check("spaces around a message are kept", sent[1:] == [turn(2048, start + user("    return x    "))])

sent, seen, code = run(["/paste", "def a():", "    return 1", "", "/reset", "/end", "And?"], [plus(a1) + done, plus(a2) + done])
check("paste", sent[1:] == [turn(2048, start + user("def a():\n    return 1\n\n/reset")), turn(2048, user("And?"))])

sent, seen, code = run(["Hi", "/reset", "Next"], [plus(a1) + done, ["error busy"], plus(a2) + done])
check("a refused reset keeps the chat", sent[1:] == [turn(2048, start + user("Hi")), "reset", turn(2048, user("Next"))] and "New chat" not in seen)

sent, seen, code = run(["Hi"], [["open error no room"]])
check("an engine that does not start is an error", code == 1 and len(sent) == 1)
sent, seen, code = run(["Hi"], [["open ready 1"]], "--room", "2")
check("a wrong room is an error", code == 1 and len(sent) == 1)

sent, seen, code = run(["Hi"], [plus(a1) + done], "--most", "9")
check("--most", sent[1:] == [turn(9, start + user("Hi"))])

sent, seen, code = run(["Next"], [plus(a1) + done, plus(a2) + done], interrupt=("Hi\n", "end\n\n> "))
check("Ctrl-C at the prompt keeps the chat", sent[1:] == [turn(2048, start + user("Hi")), turn(2048, user("Next"))] and code == 0)

sent, seen, code = run([], [plus(a1[:9]) + ["hang"]], interrupt=("Hi\n", "Let me"))
try:
    os.kill(int(sent[-1].split()[1]), 0)
    alive = True
except ProcessLookupError:
    alive = False
check("Ctrl-C in an answer ends the engine too", code == 130 and not alive)

sent, seen, code = run(["Hi", "Still there?"], [plus(a1) + done])
check("a dead engine is an error, and says why", code == 1 and run.stderr == "out of paper\nthe engine stopped, exit code 3\n" and "speed" not in seen)

sent, seen, code = run(["Hi", "And?"], [plus(a1) + done, plus(a2) + done])
check("no speed lines unless asked", run.stderr == "")
sent, seen, code = run(["Hi", "And?"], [plus(a1) + done, plus(a2) + done], "--speed")
check("--speed", run.stderr == "speed 2\nspeed 1\n")

sent, seen, code = run(["Hi"], [plus(a1) + done], "--temp", "0.7", "--seed", "5")
check("--temp and --seed reach the engine", sent[0].endswith(f" 16384 {STOP} --temp 0.7 --seed 5") and run.stderr == "")
sent, seen, code = run(["Hi"], [plus(a1) + done], "--temp", "1")
seed = sent[0].split()[-1]
check("a seed that was not given is shown", 0 <= int(seed) < 2**32 and run.stderr == f"--seed {seed} repeats this\n")
sent, seen, code = run(["Hi", "/reset", "Hi"], [plus(a1) + done, plus(a1) + done], "--temp", "1")
first, second = sent[0].split()[-1], sent[2].split()[-1]
check("a new chat gets a new seed", sent[2] == f"reset {second}" and first != second and f"--seed {second} repeats this\n" in run.stderr)
sent, seen, code = run(["Hi", "/reset", "Hi"], [plus(a1) + done, plus(a1) + done], "--temp", "1", "--seed", "5")
check("a given seed stays", sent[2] == "reset" and run.stderr == "")
sent, seen, code = run(["Hi"], [plus(a1) + done], "--temp", "0", "--seed", "5")
check("--temp 0 is today's command", sent[0].endswith(f" 16384 {STOP}") and run.stderr == "")
for flags in (["--seed", "5"], ["--temp", "-1"], ["--temp", "nan"], ["--temp", "inf"], ["--temp", "0.009"], ["--temp", "101"], ["--temp", "1", "--seed", "-1"], ["--temp", "1", "--seed", str(2**32)]):
    r = subprocess.run([sys.executable, cli, "--chat", *flags, "--build", "/nowhere", model, "Hi"], capture_output=True, text=True)
    check(f"refused: {flags}", r.returncode == 2 and "error: --" in r.stderr)

print(f"chat_talk: {total - bad} of {total} ok")
sys.exit(bad > 0)
