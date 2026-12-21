"""Run the reference on a text: loss, next-token guesses, optional activation dump."""
import argparse
import pathlib
import time

import numpy as np
from tokenizers import Tokenizer

from ixref.model import Model

ap = argparse.ArgumentParser()
ap.add_argument("model", type=pathlib.Path)
ap.add_argument("--text", type=pathlib.Path, required=True)
ap.add_argument("--max-tokens", type=int, default=64)
ap.add_argument("--dump", type=pathlib.Path)
ap.add_argument("--trace", type=pathlib.Path, help="every visit's inputs and outputs, see README")
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()

tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
ids = np.array(tok.encode(args.text.read_text(), add_special_tokens=False).ids[: args.max_tokens])
model = Model(args.model / "model-00001-of-00001.safetensors", print if args.verbose else lambda *_: None)
stats = {"zero_in": [], "zero_mid": [], "ids": [], "features": []}
model.trace = {} if args.trace else None
t0 = time.time()
y = model.hidden(ids, stats)
logits = model.logits(y).astype(np.float64)
top = logits.max(-1, keepdims=True)
logp = logits - top - np.log(np.exp(logits - top).sum(-1, keepdims=True))
loss = -logp[np.arange(len(ids) - 1), ids[1:]]
best = logits.argmax(-1)
print(f"tokens {len(ids)}  loss {loss.mean():.3f} nats  top-1 {np.mean(best[:-1] == ids[1:]):.3f}  seconds {time.time() - t0:.0f}")
print("next after the text:", [tok.decode([i]) for i in np.argsort(-logits[-1])[:5]])
if args.trace:
    np.savez(args.trace, tokens=ids, y=y, **model.trace)
if args.dump:
    np.savez(args.dump, tokens=ids, y=y, loss=loss, **{k: np.stack(v) for k, v in stats.items()})
