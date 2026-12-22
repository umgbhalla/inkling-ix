"""Does the model already know its answer after pass 1 or 2? And how much changes between passes?

usage: exits.py MODEL_DIR tokens.npz COUNT OUT.npz
Exit "coda": pass output goes through layers 18-23 and the head. Exit "none": straight to the head.
All tokens use the same exit, so an exit sees earlier tokens in its own version of the memory.
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ref"))
from ixref import ops  # noqa: E402
from ixref.formats import F32, widen_bf16  # noqa: E402
from ixref.model import Model  # noqa: E402

root, src, count, dst = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
m = Model(root / "model-00001-of-00001.safetensors")
w, ids = m.w, np.load(src)["tokens"][:count]
t0, seen, stats = time.time(), {}, None


def moe(self, l, x, st, inner=Model.moe_block):
    q = ops.rmsnorm(x, self.w(f"model.llm.layers.{l}.mlp_norm.weight"))
    seen.setdefault(l, []).append((ops.quant_nvfp4 if l < 20 else ops.quant_mxfp8)(q))
    return inner(self, l, x, st)


Model.moe_block = moe


def sweep(layers, blocks, partial, bank=None):
    for l in layers:
        blocks, partial = m.visit(l, blocks, partial, bank, stats)
    return blocks, partial


def head(blocks, partial):
    y = ops.rmsnorm(ops.attn_res(blocks + [partial], w("model.llm.attn_res.output_query"))[0], w("model.llm.norm.weight"))
    return m.logits(y)


x0 = ops.rmsnorm(widen_bf16(w.raw("model.llm.embed.weight")[ids]), w("model.llm.embed_norm.weight"))
start, prelude = sweep(range(6), [], x0)
bank, tops, order, used = None, {}, {}, {}
for p in range(3):
    stats = {"zero_in": [], "zero_mid": [], "ids": [], "features": []}
    blocks, partial = sweep(range(6, 18), start, prelude, bank)
    bank = [blocks[2], partial]
    logits = {"none": head(blocks, partial)}
    b, q = sweep(range(18, 24), blocks, partial)
    logits["coda"] = head(b, q)
    used[p] = np.stack(stats["ids"])
    for k, v in logits.items():
        order[k, p] = np.argpartition(-v, 5, -1)[:, :5]
        tops[k, p] = v.argmax(-1)
    print(f"pass {p + 1} done, {time.time() - t0:.0f} s", flush=True)
final = tops["coda", 2]
print(f"tokens {count}, final answer = text {np.mean(final[:-1] == ids[1:]):.3f}")
for k in ("none", "coda"):
    for p in range(3):
        print(f"exit after pass {p + 1}, {k}: same next token {np.mean(tops[k, p] == final):.3f}, final token in its top 5 {np.mean((order[k, p] == final[:, None]).any(-1)):.3f}")
for a, b in ((0, 1), (1, 2)):
    print(f"expert inputs equal in pass {a + 1} and {b + 1}: {np.mean([(seen[l][a] == seen[l][b]).mean() for l in range(6, 18)]):.3f}")
u = lambda *a: np.mean([[len(set(np.concatenate(r))) for r in zip(*(x[v] for x in a))] for v in range(a[0].shape[0])])
print("experts per layer in the wave (token t on pass 3, t+1 on 2, t+2 on 1), layers 6-17 and 18-23:",
      round(u(used[2][:12, :-2], used[1][:12, 1:-1], used[0][:12, 2:]), 1), round(u(used[2][12:, :-2], used[1][12:, 1:-1], used[0][12:, 2:]), 1))
np.savez(dst, tokens=ids, final=final, **{f"{k}{p}": v for (k, p), v in tops.items()}, **{f"ids{p}": v for p, v in used.items()})
