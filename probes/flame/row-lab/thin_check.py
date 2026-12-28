"""CPU checks for the shared exponent in thin NVFP4 tiles. No GPU work."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "bytes"))
from ledger import LAYERS, plan, traced


def plans():
    for width in (4, 8):
        source = here.parents[1] / f"results/clean/flame-final-check{width}-list/run-1.out"
        rows, _ = traced(source, width)
        counts = Counter(len(tile) for layer, row in zip(LAYERS, rows) if layer < 20
                         for tiles in plan(row).values() for tile in tiles)
        assert sum(k * v for k, v in counts.items()) == 44 * 8 * width
        for size in (4, 2):
            n = counts[size] + counts[size - 1]
            words = n * 2304 * (2304 + 1152) // 8
            print(f"check{width} {size}-user grid [M] full={counts[size]} short={counts[size-1]} "
                  f"[S] words={words} mul_saved={words*7} [E] equivalent_ms={words*7/3.97e9:.3f}")


def verify(model):
    # Engine.swift's 256 FP8 table entries, including its finite high encoding.
    table = []
    for b in range(256):
        e, m = b >> 3 & 15, b & 7
        mag = m * 2.0**-9 if e == 0 else (8 + m) * 2.0**(e - 10)
        table.append(-mag if b & 128 else mag)
    fp8 = np.array(table, dtype=np.float32)
    raw = np.array([((b & 7) << 9) | ((b & 8) << 12) for b in range(16)], dtype=np.uint16)
    half = raw.view(np.float16).astype(np.float32)
    lift = np.float32(2**14)
    low, high, count = float("inf"), 0, 0
    min_product, max_product = float("inf"), 0
    with open(model, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))

        def tensor(name, n):
            info = header[name]
            assert info["dtype"] == "F32"
            a, b = info["data_offsets"]
            assert b - a == 4 * n
            f.seek(8 + size + a)
            return np.frombuffer(f.read(b - a), dtype="<f4")

        for l in range(20):
            for which in ("w13", "w2"):
                prefix = f"model.llm.layers.{l}.mlp.experts.{which}_weight_"
                outer = tensor(prefix + "amax", 128) / tensor(prefix + "outer_scale_denominator", 1)
                scale = outer[:, None] * fp8
                assert np.isfinite(scale).all()
                mag = np.abs(scale)
                low = min(low, float(mag[mag != 0].min()))
                high = max(high, float(mag.max()))
                old = (half * lift) * scale[:, :, None]
                new = half * (scale[:, :, None] * lift)
                assert np.array_equal(old.view(np.uint32), new.view(np.uint32)), (l, which)
                mag = np.abs(new)
                min_product = min(min_product, float(mag[mag != 0].min()))
                max_product = max(max_product, float(mag.max()))
                count += old.size
    assert low >= 2.0**-100 and high <= 2.0**100
    assert min_product >= np.finfo(np.float32).tiny and np.isfinite(max_product)
    print(f"NV all code products [M] {count} identical f32 bits, nonzero |scale| range {low:g}..{high:g}")
    print(f"nonzero [M] |lifted scale| {low*2**14:g}..{high*2**14:g}, |product| {min_product:g}..{max_product:g}")


if __name__ == "__main__":
    plans()
    verify(sys.argv[1])
