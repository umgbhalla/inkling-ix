"""Finite FP32 test of the moved power of two, including signs of zero.

This is a CPU check. Device division, half widening and compiled instructions
are tested separately by comparing actual projection buffers on Metal.
"""

import json
import os
from pathlib import Path
import struct

import numpy as np


def compare(outer):
    nibble = np.arange(16, dtype=np.uint16)
    bits = ((nibble & 7) << 9) | ((nibble & 8) << 12)
    small = bits.view(np.float16).astype(np.float32)
    code = np.arange(256)
    e = (code >> 3) & 15
    m = code & 7
    magnitude = np.where(e == 0, m * 2.0**-9, np.ldexp(8.0 + m, e - 10))
    table = np.where(code & 128, -magnitude, magnitude).astype(np.float32)
    restore = np.float32(2**14)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
        scale = outer[:, None].astype(np.float32) * table
        if not np.all(np.isfinite(scale)):
            raise ValueError("invalid scale")
        stock = scale[:, :, None] * (small * restore)
        fold = (scale * restore)[:, :, None] * small
        if not np.array_equal(stock.view(np.uint32), fold.view(np.uint32)):
            raise ValueError("weight mismatch")
        nonzero = np.abs(scale[scale != 0])
        if not nonzero.size:
            raise ValueError("all scales zero")
        return stock.size, float(nonzero.min()), float(nonzero.max())


def run(model):
    with Path(model).open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))

        def read(key, count):
            rec = header[key]
            lo, hi = rec["data_offsets"]
            if rec["dtype"] != "F32" or rec["shape"] != [count] or hi - lo != 4 * count:
                raise ValueError(key)
            f.seek(8 + n + lo)
            buf = f.read(hi - lo)
            if len(buf) != hi - lo:
                raise ValueError(key)
            return np.frombuffer(buf, dtype="<f4")

        cases = []
        for layer in range(20):
            for proj in ["w13", "w2"]:
                name = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
                amax = read(name + "_amax", 128)
                denom = read(name + "_outer_scale_denominator", 1)
                if not np.all(amax >= 0) or not denom[0] > 0:
                    raise ValueError(name)
                cases.append(compare(amax / denom))
    print("Projections", len(cases), "cases", sum(x[0] for x in cases), "bit mismatches 0 [M]")
    print("Nonzero absolute FP32 scales", min(x[1] for x in cases), max(x[2] for x in cases), "[M]")
    print("NumPy", np.__version__, "[S]")


if __name__ == "__main__":
    if os.getenv("IX_RUN") != "1" or not os.getenv("IX_SCRATCH"):
        raise RuntimeError("run with ixprobe")
    run(os.environ["WEIGHTS"])
