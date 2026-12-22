"""The conversation of ix.py --chat against a fake engine that follows packets/D-CHAT-KEEP.md. Needs no GPU and no weights.

usage: uv run --with tokenizers==0.23.1 python engine/tests/chat_talk.py MODEL_DIR     (reads tokenizer.json only)
"""
import json
import pathlib
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

model = pathlib.Path(sys.argv[1])
cli = pathlib.Path(__file__).parents[1] / "ix.py"
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
SYSTEM, USER, MODEL, TEXT, THINKING, END, STOP = 200002, 200000, 200001, 200004, 200008, 200010, 200006
FAKE = """#!{python}
import json, sys
replies = json.load(open({replies!r}))
log = open({log!r}, "w")
print(*sys.argv[1:], file=log, flush=True)
print("ready", sys.argv[3], flush=True)
for line in sys.stdin:
    print(line.strip(), file=log, flush=True)
    if line.strip() == "reset":
        print("ready", sys.argv[3], flush=True)
        continue
    if not replies:
        sys.exit(3)
    print(*replies.pop(0), sep="\\n", flush=True)
"""


def plus(ids, size=1):
    return ["+ " + " ".join(map(str, ids[i:i + size])) for i in range(0, len(ids), size)]


def say(thinking, answer):
    return [MODEL, THINKING, *encode(thinking), END, MODEL, TEXT, *encode(answer), END, STOP]


def user(text):
    return [USER, TEXT, *encode(text), END]


def turn(count, ids):
    return " ".join(map(str, ["turn", count, *ids]))


def run(lines, replies, *flags):
    """What the engine was sent, what the user saw, and the exit code."""
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "replies").write_text(json.dumps(replies))
        (d / "ix").write_text(FAKE.format(python=sys.executable, replies=str(d / "replies"), log=str(d / "log")))
        (d / "ix").chmod(0o755)
        r = subprocess.run([sys.executable, cli, "--chat", *flags, "--build", d, model], input="".join(x + "\n" for x in lines),
                           capture_output=True, text=True, timeout=60)
        return (d / "log").read_text().splitlines(), r.stdout, r.returncode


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

for cut in range(1, len(a1)):
    sent, seen, code = run(["/more", "Hi", "Not now", "/more", "/more", "Next"], [plus(a1[:cut]) + ["done count 9"], plus(a1[cut:]) + done, plus(a2) + done])
    ok = sent[1:] == [turn(2048, start + user("Hi")), "more 2048", turn(2048, user("Next"))]
    glued = seen.replace("\n[cut after 2048 tokens: /more goes on, /reset starts again]\n\n> The last answer was cut. Use /more or /reset.\n\n> ", "")
    # spaces at the cut are held back, then printed with the rest
    check(f"cut after {cut} tokens", ok and code == 0 and f"[thinking]\nLet me see.\n\nYes.\n\n[answer]\n{hard}\n\n" in glued and "\ufffd" not in seen)

sent, seen, code = run(["Hi", "/more", "More?", "/reset", "Hello"], [plus(a1[:9]) + ["done room 500"], plus(a2) + done])
check("full chat: only reset", sent[1:] == [turn(2048, start + user("Hi")), "reset", turn(2048, start + user("Hello"))])
check("nothing left over after reset", seen.endswith("New chat.\n\n> [thinking]\nAgain.\n\n[answer]\nTwo.\n\n> \n"))

sent, seen, code = run(["Hi", "Shorter"], [["error too long"], plus(a2) + done])
check("a refused first turn sends the start again", sent[1:] == [turn(2048, start + user("Hi")), turn(2048, start + user("Shorter"))] and "Refused: too long" in seen)

sent, seen, code = run(["Hi", "/nonsense", "/usr/bin is what?", "/exit", "never"], [plus(a1) + done, plus(a2) + done])
check("commands", sent[1:] == [turn(2048, start + user("Hi")), turn(2048, user("/usr/bin is what?"))] and code == 0)

sent, seen, code = run(["Hi", "Still there?"], [plus(a1) + done])
check("a dead engine is an error", code != 0)

print(f"chat_talk: {total - bad} of {total} ok")
sys.exit(bad > 0)
