"""Picks prompts from Spec-Bench and writes them as token ids, before any speed is seen.

usage: prompts.py question.jsonl MODEL_DIR OUT [PER_CATEGORY]
Per category: the first PER_CATEGORY questions in the order of sha256(question_id). First turn only.
Two files per question: think (effort 0.9, the default) and direct (effort 0, the least thinking).
"""
import collections
import hashlib
import json
import pathlib
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "engine"))
from chat import END, SYSTEM, TEXT, USER  # noqa: E402

source, model, out = map(pathlib.Path, sys.argv[1:4])
most = int(sys.argv[4]) if len(sys.argv) > 4 else 6
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
rows = sorted(map(json.loads, source.open()), key=lambda r: hashlib.sha256(str(r["question_id"]).encode()).hexdigest())
taken, chosen = collections.Counter(), []
for r in rows:
    if taken[r["category"]] == most:
        continue
    taken[r["category"]] += 1
    for mode, effort in (("think", "0.9"), ("direct", "0")):
        ids = [SYSTEM, TEXT, *encode(f"Thinking effort level: {effort}"), END, USER, TEXT, *encode(r["turns"][0]), END]
        name = f"{r['category']}-{r['question_id']}-{mode}"
        (out / f"{name}.ids").write_text(" ".join(map(str, ids)))
        chosen.append(dict(name=name, category=r["category"], question=r["question_id"], mode=mode, prompt_tokens=len(ids)))
(out.parent / "chosen.json").write_text(json.dumps(chosen, indent=1) + "\n")
print(len(chosen), "files", dict(taken), "longest", max(c["prompt_tokens"] for c in chosen))
