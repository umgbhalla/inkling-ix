"""Check BF16 loading through a real tensor file, including NaN payloads."""
import json
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ixref.formats import Weights, widen_bf16  # noqa: E402


def test_widen():
    words = np.arange(65536, dtype="<u2").reshape(256, 256)
    header = json.dumps({"all": {"dtype": "BF16", "shape": list(words.shape),
                                 "data_offsets": [0, words.nbytes]}}).encode()
    header += b" " * (-len(header) % 8)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "all.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + words.tobytes())
        weights = Weights(path)
        loaded = weights("all")
        assert loaded.dtype == np.float32 and loaded.shape == words.shape
        bits = loaded.view(np.uint32)
        np.testing.assert_array_equal(bits >> 16, words)
        np.testing.assert_array_equal(bits & 0xffff, 0)
        assert not np.shares_memory(loaded, weights.raw("all"))
        raw = weights.raw("all")
        for rows in (raw[3], raw[::-1, ::3], raw[[2, 0, 2]], raw[:, :0], raw.T):
            expected = rows.astype(np.uint32) << 16
            result = widen_bf16(rows)
            assert result.shape == rows.shape and result.flags.c_contiguous
            np.testing.assert_array_equal(result.view(np.uint32), expected)
            assert not np.shares_memory(result, raw)
        print(f"All {words.size} [M] BF16 words preserved bit for bit.")


if __name__ == "__main__":
    test_widen()
