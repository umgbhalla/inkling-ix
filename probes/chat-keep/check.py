"""One leased chat check. Compare every emitted ID with fresh plain generation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from cases import COUNT, ENGINE_DATA, cases, read

VOCAB = 200058


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tokens(values):
    return " ".join(map(str, values))


def parse_ids(fields):
    require(fields and all(x.isascii() and x.isdecimal() for x in fields), "expected decimal IDs")
    values = tuple(map(int, fields))
    require(all(0 <= i < VOCAB for i in values), "invalid ID")
    return values


def compare(label, actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            raise ValueError(f"{label} ID at offset {i} [M] got {a}, expected {b} [M]")
    require(len(actual) == len(expected),
            f"{label} length {len(actual)}, expected {len(expected)} [M]")


def fingerprint(case):
    data = [case.prompt, case.answer, case.question, COUNT]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def settings(mode, drafter=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("IX_") or k in ("IX_RUN", "IX_SCRATCH")}
    env["IX_DRAFT"] = "0" if mode == "plain" else "1"
    if mode == "redhat":
        require(drafter and drafter.is_file(), "Red Hat weights required")
        env["IX_DRAFTER"] = str(drafter)
    return env


def reference(case, engine, model):
    # Independent full reread. A broken first turn cannot change this prompt.
    env = settings("plain")
    env["IX_STOP"] = str(case.stop)
    with tempfile.NamedTemporaryFile(dir=os.environ["IX_SCRATCH"], mode="w") as ids:
        ids.write(tokens(case.reread))
        ids.flush()
        run = subprocess.run([engine, "generate", model, ids.name, str(COUNT)],
                             env=env, stdout=subprocess.PIPE, text=True, check=True)
    return parse_ids(run.stdout.split())


def validate_answer(case, gold):
    require(len(gold) <= COUNT and len(gold) > 0, "bad reference length")
    require(case.stop not in gold[:-1], "tokens after reference stop")
    require(gold[-1] == case.stop or len(gold) == COUNT, "truncated reference")


def receive(stream):
    emitted = []
    for line in stream:
        fields = line.split()
        require(fields, "empty protocol line")
        if fields[0] == "+":
            emitted.extend(parse_ids(fields[1:]))
            continue
        if fields[0] == "error" and len(fields) > 1:
            return "error", None, tuple(emitted)
        if fields[0] == "ready" and len(fields) == 2:
            return "ready", int(fields[1]), tuple(emitted)
        if len(fields) == 3 and fields[0] == "done" and fields[1] in ("stop", "count", "room"):
            return fields[1], int(fields[2]), tuple(emitted)
        raise ValueError(f"invalid response {line[:120]!r}")
    raise ValueError("unexpected EOF")


def script(case, gold, room):
    """Yield command, expected status, USED and IDs, including refusal and reset probes."""
    yield None, "ready", room, ()
    yield "more 1", "error", None, ()
    at = 0
    for size in case.cuts:
        command = f"turn {size} {tokens(case.prompt)}" if not at else f"more {size}"
        yield command, "count", len(case.prompt) + at + size, case.answer[at:at + size]
        yield "turn 1 42", "error", None, ()
        at += size
    command = "more 12" if at else f"turn {len(case.answer) + 12} {tokens(case.prompt)}"
    yield command, "stop", case.cursor + 1, case.answer[at:]
    yield "more 1", "error", None, ()
    used = len(case.reread) + len(gold)
    # The chat protocol gives a full room precedence when STOP uses the last slot.
    reason = "room" if used == room else "stop" if gold[-1] == case.stop else "count"
    yield f"turn {COUNT} {tokens(case.question)}", reason, used, gold
    if reason != "stop":
        yield "turn 1 42", "error", None, ()
    if reason == "room":
        yield "more 1", "error", None, ()
    yield "reset", "ready", room, ()
    yield "more 1", "error", None, ()
    # Force a read after reset. The old convolution ring must not leak into it.
    ids = read(ENGINE_DATA / "short.ids")
    picked = read(ENGINE_DATA / "short.instruct.expected")[:4]
    yield f"turn 4 {tokens(ids)}", "count", len(ids) + 4, picked


def verify(case, gold, room, exchange):
    validate_answer(case, gold)
    require(room >= len(case.reread) + COUNT, "room too small for unambiguous comparison")
    replies = []
    for index, (cmd, status, used, expected) in enumerate(script(case, gold, room)):
        actual, size, got = exchange(cmd)
        label = f"{case.name} reply {index} [M]"
        compare(label, got, expected)
        require((actual, size) == (status, used),
                f"{label} got {actual} {size}, expected {status} {used} [M]")
        replies.append((actual, size, got))
    return replies


def check(case, gold, engine, model, room, env):
    with subprocess.Popen([engine, "chat", model, str(room), str(case.stop)],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def exchange(command):
            if command is not None:
                print(command, file=proc.stdin, flush=True)
            return receive(proc.stdout)
        try:
            replies = verify(case, gold, room, exchange)
            proc.stdin.close()
            require(not proc.stdout.read(), "extra response after reset test")
            require(proc.wait() == 0, "engine failed at EOF")
            return replies
        finally:
            if proc.poll() is None:
                proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("case", choices=cases())
    ap.add_argument("mode", choices=("reference", "plain", "copy", "redhat"))
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--drafter", type=Path)
    ap.add_argument("--exact-room", action="store_true")
    args = ap.parse_args()
    require(os.environ.get("IX_RUN") and os.environ.get("IX_SCRATCH"), "use ixprobe")
    case = cases()[args.case]
    record = dict(case=case.name, mode=args.mode, prompt_hash=fingerprint(case),
                  cursor=case.cursor, width=1 + len(case.question), stop=case.stop)
    if args.mode == "reference":
        gold = reference(case, args.engine, args.model)
        validate_answer(case, gold)
    else:
        require(args.gold, "--gold file required")
        baseline = json.loads(args.gold.read_text())
        require(baseline["mode"] == "reference" and baseline["prompt_hash"] == fingerprint(case),
                "wrong reference")
        gold = parse_ids([str(x) for x in baseline["ids"]])
        room = len(case.reread) + COUNT if args.exact_room else 16384
        record["room"] = room
        record["replies"] = check(case, gold, args.engine, args.model, room,
                                  settings(args.mode, args.drafter))
    print("RESULT", json.dumps(dict(record, ids=gold), separators=(",", ":")))


if __name__ == "__main__":
    main()
