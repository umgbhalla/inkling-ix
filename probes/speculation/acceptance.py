"""How many DFlash2 drafts does Base accept? Teacher-forced on dumped texts.

usage: acceptance.py MODEL_DIR DRAFTER.safetensors dump.npz [...]

greedy:  slot j counts only when slots before it drafted the text itself, because only
         then do we know the target's next token. Rates are conditional, then chained.
sampled: for text drawn from the target, mean of prod_i min(1, q_i(x_i) / p_i(x_i)) is the
         chance that rejection sampling keeps j tokens. Real text is not exactly that.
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
all_hit, all_seen, all_keep = np.zeros(SLOTS), np.zeros(SLOTS), []
for path in sys.argv[3:]:
    d = np.load(path)
    text, y = d["tokens"], d["y"]
    logits = 30 * np.tanh(y @ drafter.head.T / 30)
    best = logits.argmax(-1)
    logz = np.log(np.exp(logits.astype(np.float64)).sum(-1))
    context = drafter.context(np.concatenate([*d["features"], y], -1))
    hit, seen, keep = np.zeros(SLOTS), np.zeros(SLOTS), []
    for n in range(8, len(text) - SLOTS - 1):
        h = drafter.draft_hidden(text[n], n, context)
        ids, unary = drafter.candidates(h)
        previous, on_text = text[n], True
        ratio, kept = 1.0, []
        for j in range(SLOTS):
            row, truth = n + j, text[n + j + 1]
            if on_text:
                token = ids[j][drafter.scores(h, ids, unary, j, previous).argmax()]
                seen[j] += 1
                hit[j] += token == best[row]
                on_text, previous = token == truth, token
            s = drafter.scores(h, ids, unary, j, text[row]).astype(np.float64)
            q = np.exp(s - s.max())
            q = (q / q.sum())[ids[j] == truth].sum()
            ratio *= min(1.0, q / np.exp(logits[row, truth] - logz[row]))
            kept.append(ratio)
        keep.append(kept)
    all_hit, all_seen, all_keep = all_hit + hit, all_seen + seen, all_keep + keep
    print(f"{pathlib.Path(path).stem}: greedy {1 + np.cumprod(hit / np.maximum(seen, 1)).sum():.2f}, "
          f"sampled T=1 {1 + np.mean(keep, 0).sum():.2f} tokens per step, {len(keep)} positions")
rate = all_hit / np.maximum(all_seen, 1)
print("greedy accept rate per slot ", rate.round(3), "from", all_seen.astype(int), "cases")
print("sampled chance of keeping >=j", np.mean(all_keep, 0).round(3))
print(f"ALL: greedy {1 + np.cumprod(rate).sum():.2f}, sampled T=1 {1 + np.mean(all_keep, 0).sum():.2f} tokens per step (max 8)")
