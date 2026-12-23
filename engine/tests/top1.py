"""top1.py on made-up data, no model and no GPU.   uv run --with numpy --with scipy python engine/tests/top1.py"""
import json
import pathlib
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import top1  # noqa: E402

H, VOCAB = 2304, 40
rng = np.random.default_rng(5)
head = np.zeros((VOCAB, H), np.float32)
head[np.arange(VOCAB), np.arange(VOCAB)] = 1  # the score of token i is state[i], capped


def cap(x):
    return 30 * np.tanh(x / 30)


def state(best, other=None, gap=0.0):
    """A state whose top token is `best`, with `other` lower by `gap` after the cap."""
    y = np.zeros(H, np.float32)
    y[best] = 10
    if other is not None:
        y[other] = 30 * np.arctanh((cap(10) - gap) / 30)
    return y


def refused(call, *a):
    try:
        call(*a)
    except (SystemExit, ValueError, AssertionError, FileNotFoundError) as e:
        return not (isinstance(e, SystemExit) and e.code in (0, None))
    return False


# The state before a token is the one that predicts it. Planted: a small and a large flip.
tokens, kinds = rng.integers(0, 30, 200), np.zeros(150, int)  # 50 tokens of prompt
states = np.stack([state(t) for t in tokens[1:]] + [state(0)])
small, big = 120, 150  # places of tokens
states[small - 1], states[big - 1] = state(35, tokens[small], 0.4), state(36, tokens[big], 1.5)
states[0] = state(39)  # inside the prompt: never looked at
top, gap = top1.compare(top1.readers(states, tokens, kinds), tokens[50:], head)
flips = np.nonzero(top != tokens[50:])[0]
assert list(flips) == [small - 50, big - 50] and len(top) == 150
assert np.allclose(gap[flips], [0.4, 1.5], atol=1e-4) and np.delete(gap, flips).max() == 0
late = top1.compare(top1.readers(np.roll(states, 1, 0), tokens, kinds), tokens[50:], head)[0]
assert np.mean(late != tokens[50:]) > 0.8, "reading one state too late must show"
for bad in (np.nan, np.inf, -np.inf):  # the cap would hide an infinity
    broken = states.copy()
    broken[100, 3] = bad
    with np.errstate(invalid="ignore"):
        assert refused(top1.compare, top1.readers(broken, tokens, kinds), tokens[50:], head)

# Limits. No flips at all: the exact limit is 1 - 0.05^(1/n). Flips that sit in one row: the error over rows is the larger one.
low, high = top1.limits([0] * 10, [100] * 10)
assert low == 0 and np.isclose(high, 1 - 0.05 ** (1 / 1000))
spread, heap = top1.limits([1] * 20, [100] * 20), top1.limits([20] + [0] * 19, [100] * 20)
assert heap[0] < spread[0] < 0.01 < spread[1] < heap[1]
hits = np.zeros(2)
for _ in range(2000):  # how often each limit is on the right side, with rows of unlike size and unlike rate
    n = rng.integers(20, 400, 60)
    low, high = top1.limits(rng.binomial(n, 0.02 * rng.gamma(4, 1 / 4, 60)), n)
    hits += low <= 0.02, high >= 0.02
assert (hits / 2000 > 0.92).all(), hits / 2000

# Rendering: the format, the kinds, and a count that does not fit.
encode = lambda s: [ord(c) for c in s]  # noqa: E731
row = dict(id="a", messages=[dict(role="user", content="hi"), dict(role="assistant", reasoning_content="abc", content="de")],
           thinking_tokens=3, answer_tokens=2, total_tokens=11)
got, kinds = top1.render(row, encode)
assert got[-11:] == [200001, 200008, 97, 98, 99, 200010, 200001, 200004, 100, 101, 200010] and got[-15:-11] == [200004, 104, 105, 200010]
assert kinds == [0, 0, 1, 1, 1, 0, 0, 0, 2, 2, 0]
assert refused(top1.render, row | dict(total_tokens=12), encode)

# The whole way, 200 rows and 16 control rows, through files.
with tempfile.TemporaryDirectory() as temp:
    root = pathlib.Path(temp)
    ids, hidden, scores, control, expected = (root / n for n in ("ids", "hidden", "scores", "control", "expected"))
    for folder in (ids, hidden, control, expected):
        folder.mkdir()
    words = (head.view(np.uint32) >> 16).astype("<u2")
    info = {"model.llm.unembed.weight": dict(dtype="BF16", shape=[VOCAB, H], data_offsets=[0, words.nbytes])}
    header = json.dumps(info).encode()
    header += b" " * (-len(header) % 8)
    (root / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + words.tobytes())
    kinds = [0] * 2 + [1] * 50 + [2] * 68  # after 20 tokens of prompt

    def row(folder, n):
        t = rng.integers(0, 30, 140)
        (folder / f"{n:03}.ids").write_text(" ".join(map(str, t)))
        (folder / f"{n:03}.kinds").write_text(" ".join(map(str, kinds)))
        return t

    def make(places):
        """Rows with large flips: places[n] holds the places of the flipped tokens of row n."""
        for f in [*ids.glob("*"), *hidden.glob("*"), *scores.glob("*")]:
            f.unlink()
        states = {}
        for n in range(top1.ROWS):
            t = row(ids, n)
            y = np.stack([state(x) for x in t[1:]] + [state(0)])
            for at in places.get(n, []):
                y[at - 1] = state(37, t[at], 2.0)
            states[n] = y
        top1.note(hidden, rows=top1.rows_digest(ids), weights=weights, engine=engine)
        for n, y in states.items():
            y.tofile(hidden / f"{n:03}.f32")
        top1.score(ids, root, hidden, scores)
        return top1.report(ids, scores, control, expected)

    # Pins: a build whose tables are a link to a folder, and files that change.
    model, build = root / "model-00001-of-00001.safetensors", root / "build"
    (root / "tables").mkdir(), build.mkdir()
    (root / "tables/packed.bin").write_text("a"), (build / "ix").write_text("b"), (build / "x.air").write_text("c")
    (build / "packed").symlink_to(root / "tables")
    assert refused(top1.pinned, ids, model), "not pinned yet"
    top1.pin(root, model, build)
    weights, engine = top1.pinned(ids, model), top1.pinned(ids, build)
    assert [p.name for p in top1.files(build)] == ["ix", "packed.bin"]
    (root / "tables/packed.bin").write_text("other")
    assert refused(top1.pinned, ids, build) and refused(top1.pin, root, build)
    for n in range(top1.CONTROL):  # one large flip in an answer in all 16 rows together
        t = row(control, n)[20:]
        flip = (np.arange(120) == 60) & (n == 0)
        np.savez(expected / f"{n:03}.npz", theirs=t, top=np.where(flip, 37, t), gap=np.where(flip, 2.0, 0.0))

    top1.note(expected / "new", rows=top1.rows_digest(control), weights=weights, code=top1.code_digest())
    (expected / "new/made_from.txt").rename(expected / "made_from.txt")

    assert make({n: [80] for n in range(3)}) == []
    rows, large = top1.table(ids, scores, top1.ROWS, True)
    assert rows.sum(0).tolist() == [[400, 0, 0], [10000, 0, 0], [13600, 3, 3]] and len(large) == 3 and large[0][1:3] == (60, "answer")
    # Nothing may be mixed: other rows, other code, a changed token, a gap that cannot be.
    for name, part in (("rows", "x"), ("code", "x"), ("weights", "x")):
        assert refused(lambda: top1.note(scores, **(top1.noted(scores) | {name: part})))
    note = (scores / "made_from.txt").read_text()
    (scores / "made_from.txt").write_text(note.replace(top1.code_digest(), "x"))
    assert refused(top1.report, ids, scores, control, expected) and refused(top1.score, ids, root, hidden, scores)
    (scores / "made_from.txt").unlink()
    assert refused(top1.score, ids, root, hidden, scores), "files without a note"
    (scores / "made_from.txt").write_text(note)
    good = dict(np.load(scores / "005.npz"))
    for name, value in (("theirs", 39), ("top", -1), ("gap", np.nan), ("gap", -1.0), ("gap", 3.0)):
        wrong = {k: v.copy() for k, v in good.items()}
        wrong[name][7] = value
        np.savez(scores / "005.npz", **wrong)
        assert refused(top1.report, ids, scores, control, expected), name
    np.savez(scores / "005.npz", **good)
    old = (ids / "005.ids").read_text()
    (ids / "005.ids").write_text("1" + old)
    assert refused(top1.report, ids, scores, control, expected), "the text changed after the run"
    (ids / "005.ids").write_text(old)
    assert top1.report(ids, scores, control, expected) == []
    (scores / "007.npz").unlink()
    assert refused(top1.report, ids, scores, control, expected), "a missing row must not go unseen"
    assert make({n: [80, 100] for n in range(200)}) == ["answer: clearly more large flips than expected"]
    assert make({9: [30, 40, 50, 80, 100]}) == ["row 009: 5 large flips in one row"]
print("top1: ok")
