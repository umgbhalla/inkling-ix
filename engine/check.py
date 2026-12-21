"""Compare an engine trace with the CPU reference, visit by visit.

usage: check.py ENGINE_TRACE REFERENCE_TRACE.npz
Error = largest |engine - reference| / rms(reference), per array. Sum orders differ, so expect small, not zero.
"""
import sys

import numpy as np

ref = np.load(sys.argv[2])
T = len(ref["tokens"])
visit = [("q", 3072), ("attn", 3072), ("moe_x", 2304), ("gamma", 8), ("moe_out", 2304), ("F", 2304)]
one = np.dtype([(n, "<f4", (k,)) for n, k in visit] + [("ids", "<u4", (8,)), ("k", "<u2", (1024,)), ("v", "<u2", (1024,))])
t = np.fromfile(sys.argv[1], np.dtype([("visits", one, (48,)), ("y", "<f4", (2304,)), ("next", "<u4")]))
assert len(t) == T, (len(t), T)
wide = lambda x: (x.astype(np.uint32) << 16).view(np.float32)


def error(a, b):
    b = b.reshape(a.shape)
    return np.abs(a - b).max() / np.sqrt((b * b).mean())


names = ["k", "v", "q", "attn", "moe_x", "gamma", "moe_out", "F"]
print("visit layer " + " ".join(f"{n:>8}" for n in names) + "  same experts")
for v in range(48):
    e = t["visits"][:, v]
    row = [error(wide(e[n]) if n in "kv" else e[n], ref[f"{v:02}.{n}"]) for n in names]
    same = np.mean([set(a) == set(b) for a, b in zip(e["ids"], ref[f"{v:02}.ids"])])
    print(f"{v:5} {int(ref[f'{v:02}.layer']):5} " + " ".join(f"{x:8.4f}" for x in row) + f"  {same:.0%}")
print(f"final y error {error(t['y'], ref['y']):.4f}")
print("engine next tokens   ", t["next"].tolist())
