"""Part 0 of packets/D-INSTRUCT-ACC.md: do we pick the tokens that another engine picked? Rules are explained there.

    top1.py ids     ROWS.jsonl MODEL_DIR OUT                 token ids of rows 1 to 216 in the fixed order (needs tokenizers)
    top1.py pin     OUT MODEL.safetensors BUILD...           sha256 of weights and engines (CPU, about 20 GB). Again at the end
    top1.py control OUT/control MODEL_DIR EXPECTED [COUNT]   ref/ against ref/ in HF style: the flips to expect (CPU, slow)
    top1.py run     OUT/ids MODEL.safetensors BUILD HIDDEN [COUNT]    at most COUNT more rows through `ix hidden`. Run under ixprobe
    top1.py score   OUT/ids MODEL_DIR HIDDEN SCORES          our top token and the gap, for every token the other engine wrote (CPU)
    top1.py report  OUT/ids SCORES OUT/control EXPECTED      the flips next to the expected ones

control, run and score skip what is done, so they can stop at any time. Each output folder notes in made_from.txt what it was
made from: rows, weights, code. Anything else is refused, so a later start cannot mix two versions. The large files are read
in full only by pin. The other commands compare their path, size and time with OUT/pins.json.
"""
import hashlib
import inspect
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

SHA = "e738ebf5ab68826a402dd28c66af84b6596d2ef48636131486a2a56a6a43a576"
ROWS, CONTROL = 200, 16
LARGE = 1.0  # a gap above this: their token is less than 1/e as likely as ours
CLUSTER = 5  # so many large flips in one row are looked at in any case
SYSTEM, USER, MODEL, TEXT, THINKING, END = 200002, 200000, 200001, 200004, 200008, 200010  # tokenizer_config.json
KINDS = ["format", "thinking", "answer"]


def render(row, encode):
    """The ids of one row and the kind of each token the model wrote. The final stop token is left out: the template adds it."""
    question, answer = row["messages"]
    assert (question["role"], answer["role"]) == ("user", "assistant")
    prompt = [SYSTEM, TEXT, *encode("Thinking effort level: 0.9"), END, USER, TEXT, *encode(question["content"]), END]
    thinking, text = encode(answer["reasoning_content"]), encode(answer["content"])
    written = [MODEL, THINKING, *thinking, END, MODEL, TEXT, *text, END]
    kinds = [0, 0, *[1] * len(thinking), 0, 0, 0, *[2] * len(text), 0]
    counts = row["thinking_tokens"], row["answer_tokens"], row["total_tokens"]
    if (len(thinking), len(text), len(written)) != counts:
        raise ValueError(f"{row['id']}: our tokens differ from the published count")
    return prompt + written, kinds


def order(rows):
    return sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())


def ids(source, model, out):
    from tokenizers import Tokenizer
    data = pathlib.Path(source).read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA, "not the file of the plan"
    tok = Tokenizer.from_file(str(pathlib.Path(model) / "tokenizer.json"))
    rows = order([json.loads(line) for line in data.decode().split("\n") if line])
    for r in rows:
        t = r["teacher"]
        assert (t["decoding"], t["effort"], t["passes"], t["model"], t.get("adapter")) == ("greedy", "high", 3, "mini", None)
    for name, part in (("ids", rows[:ROWS]), ("control", rows[ROWS:ROWS + CONTROL])):
        folder = pathlib.Path(out) / name
        folder.mkdir(parents=True, exist_ok=True)
        total = 0
        for n, row in enumerate(part):
            tokens, kinds = render(row, lambda s: tok.encode(s, add_special_tokens=False).ids)
            (folder / f"{n:03}.ids").write_text(" ".join(map(str, tokens)))
            (folder / f"{n:03}.kinds").write_text(" ".join(map(str, kinds)))
            total += len(tokens)
        print(f"{name}: {len(part)} rows, {total} tokens")


def load(path):
    """Ids of the whole row, and the kind of each written token. The written tokens are the last ones."""
    tokens, kinds = (np.array(path.with_suffix(s).read_text().split(), int) for s in (".ids", ".kinds"))
    return tokens, kinds


def digest(paths):
    """One sha256 over the names and contents of files."""
    total = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            total.update(f"{p.name} {hashlib.file_digest(f, 'sha256').hexdigest()}\n".encode())
    return total.hexdigest()


def files(path):
    """The file, or all files of an engine build. Its tables are links to folders, so links are followed."""
    path = pathlib.Path(path)
    if path.is_file():
        return [path]
    found = [pathlib.Path(d) / f for d, _, names in os.walk(path, followlinks=True) for f in names if not f.endswith(".air")]
    return sorted(found) or sys.exit(f"nothing in {path}")


def stamp(path):
    s = path.resolve().stat()
    return [s.st_size, s.st_mtime_ns]


def pin(out, *paths):
    book = pathlib.Path(out) / "pins.json"
    pins = json.loads(book.read_text()) if book.exists() else {}
    for p in [f for path in paths for f in files(path)]:
        before, key = stamp(p), str(p.resolve())
        with open(p, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if stamp(p) != before or pins.get(key, [sha])[-1] != sha:
            sys.exit(f"{p} has changed")
        pins[key] = [*before, sha]
    book.write_text(json.dumps(pins, indent=1))
    print(f"{len(pins)} files pinned")


def pinned(folder, path):
    """One sha256 for a pinned file or build, without reading it again."""
    book = pathlib.Path(folder).parent / "pins.json"
    pins, total = json.loads(book.read_text()) if book.exists() else {}, hashlib.sha256()
    for p in files(path):
        known = pins.get(str(p.resolve()))
        if known is None or known[:2] != stamp(p):
            sys.exit(f"{p} is not pinned, or has changed: run pin")
        total.update(f"{p.name} {known[2]}\n".encode())
    return total.hexdigest()


def rows_digest(folder):
    return digest([*pathlib.Path(folder).glob("*.ids"), *pathlib.Path(folder).glob("*.kinds")])


def code_digest():
    """ref/ and the functions here that decide a score. The report may change without a new run."""
    ref = pathlib.Path(__file__).parents[1] / "ref"
    here = "".join(inspect.getsource(f) for f in (load, control, score, compare, finite, readers, reference))
    return digest([*(ref / "ixref").glob("*.py"), ref / "hf_style.py"]) + hashlib.sha256(here.encode()).hexdigest()


def note(out, **parts):
    """Opens an output folder. It must be new, or made from exactly the same parts."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path, text = out / "made_from.txt", json.dumps(parts, indent=1)
    if path.exists() and path.read_text() != text:
        sys.exit(f"{out} was made from other rows, weights or code. Take a new folder")
    if not path.exists() and any(out.iterdir()):
        sys.exit(f"{out} has files but no note of what they were made from. Take a new folder")
    path.write_text(text)
    return out


def noted(out):
    return json.loads((pathlib.Path(out) / "made_from.txt").read_text())


def run(folder, model, build, hidden, count=ROWS):
    build, model = pathlib.Path(build), pathlib.Path(model)
    hidden = note(hidden, rows=rows_digest(folder), weights=pinned(folder, model), engine=pinned(folder, build))
    todo = [p for p in sorted(pathlib.Path(folder).glob("*.ids")) if not (hidden / f"{p.stem}.f32").exists()]
    for path in todo[:int(count)]:
        part = hidden / f"{path.stem}.part"
        subprocess.run([build / "ix", "hidden", model, path, part], check=True)
        part.rename(hidden / f"{path.stem}.f32")
    print(f"{min(len(todo), int(count))} rows done, {max(len(todo) - int(count), 0)} left")


def finite(raw):
    """Raw scores of the head. Checked before the cap, which would turn an infinity into 30."""
    if not np.isfinite(raw).all():
        raise ValueError("a score is not finite")
    return raw


def compare(states, theirs, head):
    """Our top token for each state, and the gap: our score for it minus our score for theirs. 0 if they are the same token."""
    assert len(states) == len(theirs)
    top, gap = [], []
    for at in range(0, len(theirs), 64):
        z, them = 30 * np.tanh(finite(states[at:at + 64] @ head.T) / 30), theirs[at:at + 64]
        n = np.arange(len(them))
        top.append(z.argmax(-1))
        gap.append(z[n, top[-1]].astype(float) - z[n, them])
    return np.concatenate(top), np.concatenate(gap)


def readers(states, tokens, kinds):
    """The states that predict the written tokens: state j predicts token j + 1."""
    assert len(states) == len(tokens)
    return states[len(tokens) - len(kinds) - 1:-1]


def save(path, **arrays):
    """A file appears only when it is complete."""
    part = path.with_suffix(".part.npz")
    np.savez(part, **arrays)
    part.rename(path)


def reference(model):
    """ref/ on this machine: its folder on the path, and the head's weights."""
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ref"))
    from ixref.formats import Weights
    path = pathlib.Path(model) / "model-00001-of-00001.safetensors"
    return path, Weights(path)("model.llm.unembed.weight")[:200058]


def control(folder, model, scores, count=CONTROL):
    path, head = reference(model)
    import hf_style
    from ixref.model import Model
    ref = Model(path)
    scores = note(scores, rows=rows_digest(folder), weights=pinned(folder, path), code=code_digest())
    todo = [p for p in sorted(pathlib.Path(folder).glob("*.ids")) if not (scores / f"{p.stem}.npz").exists()]
    for p in todo[:int(count)]:
        tokens, kinds = load(p)
        ours = readers(ref.hidden(tokens), tokens, kinds)
        with hf_style.style():
            other = readers(ref.hidden(tokens), tokens, kinds)
        theirs = np.concatenate([(30 * np.tanh(finite(hf_style.raw_scores(other[at:at + 64], head)) / 30)).argmax(-1) for at in range(0, len(other), 64)])
        top, gap = compare(ours, theirs, head)
        save(scores / f"{p.stem}.npz", top=top, gap=gap, theirs=theirs)
        print(f"control row {p.stem} done", flush=True)


def score(folder, model, hidden, scores):
    path, head = reference(model)
    made = noted(hidden)
    parts = dict(rows=rows_digest(folder), weights=pinned(folder, path))
    if parts != {k: made[k] for k in parts}:
        sys.exit(f"{hidden} was made from other rows or weights")
    scores = note(scores, **parts, code=code_digest(), engine=made["engine"])
    for path in sorted(pathlib.Path(folder).glob("*.ids")):
        out, states = scores / f"{path.stem}.npz", pathlib.Path(hidden) / f"{path.stem}.f32"
        if out.exists() or not states.exists():
            continue
        tokens, kinds = load(path)
        theirs = tokens[-len(kinds):]
        top, gap = compare(readers(np.fromfile(states, "<f4").reshape(-1, head.shape[1]), tokens, kinds), theirs, head)
        save(out, top=top, gap=gap, theirs=theirs)


def limits(bad, count):
    """One-sided 95% limits, lower and upper, of sum(bad) / sum(count).

    Each is the wider of two: an error over rows, and the binomial limit. The second treats tokens as independent, which they
    are not, so it only describes. It is there because the first is zero when there are no flips.
    """
    from scipy.stats import beta, t
    bad, count = np.asarray(bad, float), np.asarray(count, float)
    n, x, total = len(bad), bad.sum(), count.sum()
    rate = x / total
    wide = t.ppf(0.95, n - 1) * np.sqrt(n / (n - 1) * ((bad - rate * count) ** 2).sum()) / total
    low = 0.0 if x == 0 else beta.ppf(0.05, x, total - x + 1)
    high = 1.0 if x == total else beta.ppf(0.95, x + 1, total - x)
    return max(min(rate - wide, low), 0.0), min(max(rate + wide, high), 1.0)


def table(folder, scores, rows, written):
    """Per row and kind: tokens, flips, large flips. And every large flip. `written`: their tokens are the ones in the text."""
    if noted(scores)["rows"] != rows_digest(folder):
        sys.exit(f"{scores} was made from other rows")
    paths = sorted(pathlib.Path(folder).glob("*.ids"))
    if len(paths) != rows:
        sys.exit(f"{folder}: {len(paths)} rows, the plan says {rows}")
    out, large = [], []
    for path in paths:
        tokens, kinds = load(path)
        s = np.load(pathlib.Path(scores) / f"{path.stem}.npz")  # a missing row is an error, not a smaller test
        top, theirs, gap = s["top"], s["theirs"], s["gap"]
        flip = top != theirs
        assert top.shape == theirs.shape == gap.shape == kinds.shape
        assert min(top.min(), theirs.min()) >= 0 and max(top.max(), theirs.max()) < 200058
        assert np.isfinite(gap).all() and (gap >= 0).all() and (gap[~flip] == 0).all()
        assert not written or (theirs == tokens[-len(kinds):]).all()
        big = flip & (gap > LARGE)
        out.append([[np.sum(kinds == k), np.sum(flip & (kinds == k)), np.sum(big & (kinds == k))] for k in range(3)])
        large += [(path.stem, int(i), KINDS[kinds[i]], int(theirs[i]), int(top[i]), float(gap[i])) for i in np.nonzero(big)[0]]
    return np.array(out), large


def report(folder, scores, control_folder, expected):
    """Returns the reasons to look for a cause. An empty list is not a proof that all is well."""
    a, b = noted(scores), noted(expected)
    if (a["weights"], a["code"]) != (b["weights"], b["code"]):
        sys.exit("the two sides were made with other weights or code")
    (ours, large), (known, _) = table(folder, scores, ROWS, True), table(control_folder, expected, CONTROL, False)
    why = []
    for k, kind in enumerate(KINDS):
        bounds = []
        for name, rows in (("expected", known), ("found", ours)):
            count, flips, big = rows[:, k].T
            bounds.append(limits(big, count))
            print(f"{kind:8} {name:8} {count.sum():6} tokens  flips {flips.sum():5} = {flips.sum() / count.sum():.3%}  "
                  f"large {big.sum():4} = {big.sum() / count.sum():.3%}, 95% limits {bounds[-1][0]:.3%} and {bounds[-1][1]:.3%}")
        if k and bounds[1][0] > bounds[0][1]:
            why.append(f"{kind}: clearly more large flips than expected")
    for n, row in enumerate(ours):
        if row[:, 2].sum() >= CLUSTER:
            why.append(f"row {n:03}: {row[:, 2].sum()} large flips in one row")
    for row in large:
        print("large flip: row %s, written token %d, %s, theirs %d, ours %d, gap %.3f" % row)
    print("\n".join(["LOOK FOR THE CAUSE", *why]) if why else "no excess of large flips found by this check")
    return why


if __name__ == "__main__":
    commands = dict(ids=ids, pin=pin, control=control, run=run, score=score, report=report)
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
