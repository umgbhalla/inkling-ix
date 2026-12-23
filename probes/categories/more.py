"""Second set: more Spec-Bench questions, other public sets, and temperatures. Same rules as prompts.py: chosen before any speed is seen.

usage: more.py FIRST_FOLDER MODEL_DIR OUT_FOLDER     FIRST_FOLDER is the one prompts.py filled. Downloads the first 100 rows of each set.
Per set: 6 rows in the order of sha256(set:row number). System texts of json and tools are put in front of the question.
"""
import collections
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "engine"))
from chat import END, SYSTEM, TEXT, USER  # noqa: E402

first, model, out = map(pathlib.Path, sys.argv[1:4])
(out / "ids").mkdir(parents=True, exist_ok=True)
(out / "sets").mkdir(exist_ok=True)
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
order = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
task = lambda language: lambda r: f"Complete this {language} function.\n\n{r['prompt']}"  # noqa: E731
turns = lambda key, who, text: lambda r: "\n\n".join(m[text] for m in r[key] if m[who] in ("system", "user", "human"))  # noqa: E731
SETS = {  # name: dataset, config, split, row -> question
    "code-python": ("openai/openai_humaneval", "openai_humaneval", "test", task("Python")),
    "code-rust": ("nuprl/MultiPL-E", "humaneval-rs", "test", task("Rust")),
    "code-js": ("nuprl/MultiPL-E", "humaneval-js", "test", task("JavaScript")),
    "math-500": ("HuggingFaceH4/MATH-500", "default", "test", lambda r: r["problem"]),
    "instructions": ("google/IFEval", "default", "train", lambda r: r["prompt"]),
    "json": ("NousResearch/json-mode-eval", "default", "train", turns("prompt", "role", "content")),
    "tools": ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", turns("conversations", "from", "value")),
    **{f"math-{name}": ("juletxara/mgsm", code, "test", lambda r: r["question"])
       for name, code in (("german", "de"), ("chinese", "zh"), ("japanese", "ja"), ("telugu", "te"))},
}
chosen = []


def add(category, question, text):
    for mode, effort in (("think", "0.9"), ("direct", "0")):
        ids = [SYSTEM, TEXT, *encode(f"Thinking effort level: {effort}"), END, USER, TEXT, *encode(text), END]
        name = f"{category}-{question}-{mode}"
        (out / "ids" / f"{name}.ids").write_text(" ".join(map(str, ids)))
        chosen.append(dict(name=name, category=category, question=question, mode=mode, prompt_tokens=len(ids)))


# 1. Spec-Bench: questions 7 to 10 of each category
taken = collections.Counter()
rows = [json.loads(l) for l in (first / "question.jsonl").open()]
for r in sorted(rows, key=lambda r: order(str(r["question_id"]))):
    taken[r["category"]] += 1
    if 6 < taken[r["category"]] <= 10:
        add(r["category"], r["question_id"], r["turns"][0])
# 2. other sets
for name, (dataset, config, split, question) in SETS.items():
    saved = out / "sets" / f"{name}.json"
    if not saved.exists():
        query = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=0, length=100))
        saved.write_bytes(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60).read())
    got = json.loads(saved.read_text())["rows"]
    for r in sorted(got, key=lambda r: order(f"{name}:{r['row_idx']}"))[:6]:
        assert not r["truncated_cells"], (name, r["row_idx"])
        add(name, r["row_idx"], question(r["row"]))
# 3. temperatures: the first two Spec-Bench questions of each category, thinking
taken = collections.Counter()
for c in json.loads((first / "chosen.json").read_text()):
    if c["mode"] == "think" and taken[c["category"]] < 2:
        taken[c["category"]] += 1
        (out / "ids" / f"{c['name']}.ids").write_text((first / "ids" / f"{c['name']}.ids").read_text())
        chosen += [dict(c, temp=t, seed=12345) for t in (0.7, 1.0)]
(out / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n")
print(len(chosen), "runs, longest prompt", max(c["prompt_tokens"] for c in chosen))
print(collections.Counter(c["category"] for c in chosen))
