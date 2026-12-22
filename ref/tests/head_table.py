"""Check the serialized head table against direct block quantization and row norms."""
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ixref.head_screen import _pack_codes, build_table  # noqa: E402


def test_code_positions():
    # Every signed five-bit value at each position, including both ends of
    # the block and every byte crossing. Also check the legacy padded layout.
    values = np.arange(-16, 16, dtype=np.int8)
    blocks = np.stack([np.roll(values, shift) for shift in range(32)])
    for rows in (blocks, blocks[:, ::-1], blocks[:, :16]):
        expected = bytearray()
        for row in rows:
            raw = 0
            for j, v in enumerate(row):
                raw |= (int(v) & 31) << (j * 5)
            expected += raw.to_bytes(20, "little")
        packed = _pack_codes(rows, 5)
        assert packed.shape == (len(rows), 20) and packed.dtype == np.uint8
        assert packed.tobytes() == expected

    # The experimental four-bit layout still uses a five-bit mask on the
    # low nibble. The high nibble is truncated at the byte boundary.
    for rows in (blocks, blocks.clip(-7, 7)):
        expected = b"".join(
            bytes(((int(lo) & 31) | (int(hi) << 4)) & 255 for lo, hi in zip(row[::2], row[1::2]))
            + bytes(4) for row in rows
        )
        assert _pack_codes(rows, 4).tobytes() == expected


def test_head_table():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(11, 2304)).astype(np.float32)
    x[0] = 0
    x[1, :32] = -0.0
    x[2, :32] = 2.0**-33  # the stored scale underflows
    x[3, :32] = np.arange(-16, 16) / 2
    x[3, 31] = 15  # unit scale and half-integer ties of both signs
    x[4, ::2] *= 1024
    words = (x.view(np.uint32) >> 16).astype("<u2")
    w = (words.astype(np.uint32) << 16).view(np.float32)
    header = {"model.llm.unembed.weight": {
        "dtype": "BF16", "shape": list(w.shape), "data_offsets": [0, words.nbytes]}}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)

    blocks = w.reshape(-1, 32)
    scale = (np.abs(blocks).max(axis=1, keepdims=True) / np.float32(15)).astype(np.float16)
    s = scale.astype(np.float32)
    codes = np.clip(np.rint(blocks / np.where(s > 0, s, np.float32(1))), -15, 15).astype(np.int8)
    packed = b"".join(sum((int(v) & 31) << (5 * i) for i, v in enumerate(row)).to_bytes(20, "little")
                      for row in codes)

    q = (codes.astype(np.float32) * s).reshape(w.shape).astype(np.float64)
    w = w.astype(np.float64)
    relative = w.shape[1] * 2.0**-24

    def norms(a):
        return np.sqrt(np.sum(a * a, axis=1))

    error = norms(w - q) + (relative / (1 - relative)) * (norms(w) + norms(q))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.safetensors"
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + words.tobytes())
        for chunk in (1, 4, len(w) + 1):
            out = Path(tmp) / str(chunk)
            meta = build_table(path, out, rows=len(w), chunk=chunk)
            assert meta == json.loads((out / "meta.json").read_text())
            assert (out / "codes.bin").read_bytes() == packed
            assert (out / "scales.bin").read_bytes() == scale.tobytes()
            bound = np.fromfile(out / "rowerr.bin", dtype=np.float32)
            assert bound.shape == error.shape
            assert np.all(bound >= error)
            assert np.all(np.nextafter(bound, np.float32(-np.inf)) < error)
    print(f"Packed bytes, scales and outward errors matched for {len(w)} rows [M].")


if __name__ == "__main__":
    test_code_positions()
    test_head_table()
