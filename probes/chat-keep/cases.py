"""Token fixtures for reuse checks. No calls to the engine under test."""
from dataclasses import dataclass
from itertools import cycle, islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_DATA = HERE.parents[1] / "engine/tests/data"
FIXTURES = HERE / "fixtures"
EOS = 200006
COUNT = 24


def read(file):
    return tuple(map(int, file.read_text().split()))


@dataclass(frozen=True)
class Case:
    name: str
    prompt: tuple[int, ...]
    answer: tuple[int, ...]
    question: tuple[int, ...]
    cuts: tuple[int, ...] = ()

    @property
    def stop(self):
        return self.answer[-1]

    @property
    def cursor(self):
        # Exclusive cache cursor. STOP is the anchor, not part of [0, cursor).
        return len(self.prompt) + len(self.answer) - 1

    @property
    def reread(self):
        return self.prompt + self.answer + self.question


def question(width):
    """Width includes the old STOP that the engine itself must feed once."""
    body = read(ENGINE_DATA / "chat.ids")
    words = body[body.index(200000) + 2:-1]
    return (200000, 200004, *islice(cycle(words), width - 4), 200010)


def cases():
    # The first two short stops are unique in their answer. They leave work
    # queued behind them under scalar decoding and can fall inside a draft.
    short = read(ENGINE_DATA / "short.ids")
    answer = read(ENGINE_DATA / "short.instruct.expected")
    result = []
    for p, width in ((31, 29), (32, 30)):
        result.append(Case(f"p{p}", short, answer[:p + 1 - len(short)], question(width)))

    # Stop during a repeated span, plus a real chat with no synthetic stop.
    code = read(FIXTURES / "code.ids")
    result.append(Case("copy", code, read(FIXTURES / "code.answer"), question(30)))
    prompt, eos = read(FIXTURES / "eos.ids"), read(FIXTURES / "eos.answer")
    result.append(Case("eos", prompt, eos, question(29)))
    # Cut immediately after each END and after the second assistant role.
    # Each 'more' resumes from the single saved anchor without a new message.
    result.append(Case("more", prompt, eos, question(29), (35, 1, 3)))

    # Pad *inside* the first user message. Prefill through the assistant
    # END. A run counts only if the first emitted token really is EOS.
    fill = read(ENGINE_DATA / "wrap.ids")
    tail = prompt[-1:] + eos[:-1]
    for p, width in ((1279, 127), (1280, 128), (4095, 255), (4096, 256),
                     (8191, 257), (8192, 257)):
        padding = tuple(islice(cycle(fill), p - len(prompt) + 1 - len(tail)))
        result.append(Case(f"p{p}", prompt[:-1] + padding + tail, (EOS,), question(width)))
    return {case.name: case for case in result}
