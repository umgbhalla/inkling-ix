"""Check that applying expert scales never changes the shared nibble table."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ixref.formats import E4M3, NIBBLES, decode_nvfp4  # noqa: E402


def test_lookup():
    codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
    table = NIBBLES.copy()
    for sample in (codes, codes[:, ::2], codes[::-1], codes[:1], codes[:, ::-1]):
        scales = np.arange(sample.size // 8, dtype=np.uint8).reshape(len(sample), -1)
        for amax in (np.float32(0), np.float32(1.25)):
            denom = np.float32(1536)
            blocks = table[sample].view(np.float32).copy().reshape(*scales.shape, 16)
            blocks *= (E4M3[scales] * (amax / denom))[..., None]
            expected = blocks.reshape(len(sample), -1).view(np.uint32)
            for _ in range(2):
                result = decode_nvfp4(sample, scales, amax, denom)
                np.testing.assert_array_equal(result.view(np.uint32), expected)
                assert not np.shares_memory(result, NIBBLES)
                result.fill(1234)
                np.testing.assert_array_equal(NIBBLES, table)
    print("Packed bytes, strided input, signed zeros and independent output passed.")


if __name__ == "__main__":
    test_lookup()
