"""Stands in for engine/build-instruct/ix: the protocol of `ix chat`, and answers that depend on every id read so far."""
import hashlib
import os
import sys
import time

END, STOP = 200010, 200006
room, slow = int(sys.argv[3]), float(os.environ.get("FAKE_SLOW", 0))
ids, state = [], "open"


def say(*words):
    print(*words, flush=True)


def answer(prompt):
    """The whole answer to these ids. It holds a character of several tokens, so that cuts can fall inside it."""
    h = hashlib.sha256(str(prompt).encode()).hexdigest()
    return [200001, 200008, *f"thinking {h[:20]}".encode(), END, 200001, 200004, *f"**{h[:8]}** \u00e9\U0001f600 {h * 2}".encode(), END, STOP]


def start():
    """Where the answer that is being written begins: behind the last message of the user."""
    last = len(ids) - 1 - ids[::-1].index(200000)
    return ids.index(END, last) + 1


def write(count):
    global state
    begin = start()
    rest = answer(ids[:begin])
    assert rest[:len(ids) - begin] == ids[begin:], "the text before this point is not what the engine wrote"
    new = rest[len(ids) - begin:][:min(count, room - len(ids))]
    for k in range(0, len(new), 7):
        time.sleep(slow)
        ids.extend(new[k:k + 7])
        say("+", *new[k:k + 7])
    state = "full" if len(ids) == room else "open" if ids[-1] == STOP else "cut"
    print(f"wrote {len(new)}", file=sys.stderr, flush=True)
    say("done", {"full": "room", "open": "stop", "cut": "count"}[state], len(ids))


say("ready", room)
for line in sys.stdin:
    word, *numbers = line.split()
    numbers = list(map(int, numbers))
    if word == "reset":
        ids, state = [], "open"
        say("ready", room)
    elif word == "more" and state == "cut":
        write(numbers[0])
    elif word == "turn" and state == "open" and len(ids) + len(numbers) - 1 < room:
        ids += numbers[1:]
        write(numbers[0])
    else:
        say("error", "refused", word, state)
