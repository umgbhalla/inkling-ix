"""Size of a FIXED-width 12-bit lossless bf16 code, for formats a GPU can decode cheaply.

Each block of 64 stores one exponent; each weight stores sign+mantissa (8 bits) and a 4-bit
exponent offset. Weights whose offset is over 14 use code 15 and go to an exception list
(row-relative position + raw bf16, 4 bytes). Same tensor filter as bf16_entropy.py.
usage: fixed12.py MODEL.safetensors
"""
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "ref"))
from ixref.formats import Weights  # noqa: E402

w = Weights(sys.argv[1])
total = {"raw": 0, "fixed12": 0, "exceptions": 0, "weights": 0, "clean blocks": 0, "blocks": 0}
by_name = {}
for name, t in w.header.items():
    if name == "__metadata__" or t["dtype"] != "BF16" or "visual" in name or name.endswith("llm.embed.weight"):
        continue
    x = w.raw(name).ravel()
    if x.nbytes < 1_000_000:
        continue
    m = re.search(r"layers\.(\d+)", name)
    reads = 3 if m and 6 <= int(m[1]) < 18 else 1
    e = ((x >> 7) & 255).reshape(-1, 64).astype(np.int16)
    exc = (e.max(1, keepdims=True) - e > 14).sum(1)
    packed = x.size * 1.5 + e.shape[0] + 4 * exc.sum()
    g = by_name.setdefault(re.sub(r"layers\.\d+", "layers.N", name), [0, 0, 0])
    for i, v in enumerate((x.nbytes, packed, int(exc.sum()))):
        g[i] += v * reads
    for k, v in (("raw", x.nbytes), ("fixed12", packed), ("exceptions", exc.sum()), ("weights", x.size),
                 ("clean blocks", (exc == 0).sum()), ("blocks", len(e))):
        total[k] += int(v) * reads
for k, (a, b, c) in sorted(by_name.items(), key=lambda t: -t[1][0]):
    print(f"{k:55s} raw {a / 1e9:.3f} GB  fixed12 {b / a:.3f}  exceptions {c * 2 / a:.4%}")
print(f"TOTAL raw {total['raw'] / 1e9:.3f} GB/token -> {total['fixed12'] / 1e9:.3f}, exceptions "
      f"{total['exceptions'] / total['weights']:.4%} of weights, blocks without any {total['clean blocks'] / total['blocks']:.2%}")
