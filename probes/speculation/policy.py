"""Which draft length pays? Free-running DFlash2 drafts on text the model wrote itself, then a cost model.

usage: policy.py MODEL_DIR DRAFTER.safetensors OUT.npz NAME:PROMPT_TOKENS:dump.npz [...]
Step 1 drafts 7 tokens at every position and stores the drafter's own probability of each and how many were right.
Step 2 (policy_sim.py) replays decoding with a given cost per step.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ref"))
from ixref.dflash2 import DFlash2  # noqa: E402
from ixref.formats import Weights  # noqa: E402

VOCAB, SLOTS = 200058, 7
w = Weights(pathlib.Path(sys.argv[1]) / "model-00001-of-00001.safetensors")
drafter = DFlash2(sys.argv[2], w, VOCAB)
out = {}
for item in sys.argv[4:]:
    name, prompt, path = item.split(":")
    d = np.load(path)
    text = d["tokens"]
    context = drafter.context(np.concatenate([*d["features"], d["y"]], -1))
    conf, good = [], []
    for n in range(int(prompt), len(text) - 1):
        h = drafter.draft_hidden(text[n], n, context)
        ids, unary = drafter.candidates(h)
        previous, c, right, alive = text[n], [], 0, True
        for j in range(SLOTS):
            s = drafter.scores(h, ids, unary, j, previous).astype(np.float64)
            q = np.exp(s - s.max())
            previous = ids[j][s.argmax()]
            c.append(1 / q.sum())
            alive = alive and n + j + 1 < len(text) and previous == text[n + j + 1]
            right += alive
        conf.append(c)
        good.append(right)
    out[name + "_conf"], out[name + "_good"] = np.array(conf), np.array(good)
    print(f"{name:6} {len(good)} positions, {1 + np.mean(good):.2f} tokens per step if always 7 drafts, "
          f"first right {np.mean(np.array(good) > 0):.2f}", flush=True)
np.savez(sys.argv[3], **out)
