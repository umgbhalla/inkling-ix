"""Rank-512 stand-in for the output head, only for the drafter's shortlist. Writes build/draft_head.bin.

usage: build_drafter.py [--out FILE] MODEL_DIR [HIDDEN ...]
HIDDEN: drafter hidden states, [n, 2304] f32, written by `ix draft` on any texts. Without any, 512 arbitrary
directions are kept: enough to run `ix draft` and collect them.

Keep the 512 directions in which hidden states vary most. Each head row then stands in for the best linear guess of
its logit from those 512 numbers. The result only chooses which rows get an exact logit.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "ref"))
from ixref.formats import Weights  # noqa: E402

RANK, VOCAB, H = 512, 200058, 2304


def bf16(x):
    u = np.ascontiguousarray(x, "<f4").view("<u4")
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


args = sys.argv[1:]
out = pathlib.Path(__file__).parent / "build" / "draft_head.bin"
if args[:1] == ["--out"]:
    out, args = pathlib.Path(args[1]), args[2:]
head = Weights(pathlib.Path(args[0]) / "model-00001-of-00001.safetensors")("model.llm.unembed.weight")[:VOCAB]
C = np.zeros((H, H)) if args[1:] else np.eye(H)
for path in args[1:]:
    x = np.fromfile(path, "<f4").reshape(-1, H).astype(np.float64)
    C += x.T @ x
U = np.linalg.eigh(C)[1][:, ::-1][:, :RANK]
small = U.T @ C @ U
B = C @ U @ np.linalg.inv(small + 1e-6 * np.trace(small) / RANK * np.eye(RANK))
rows = np.zeros(((VOCAB + 15) // 16 * 16, RANK), "<f4")
rows[:VOCAB] = head @ B.astype(np.float32)
out.write_bytes(bf16(U.T).tobytes() + bf16(rows).tobytes())
print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")
