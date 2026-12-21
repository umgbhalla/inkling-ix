"""Check rounded words, including signed zeros, halfway ties and special values."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ixref.formats import bf  # noqa: E402


def check(x):
    original = x.tobytes()
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    # Original expression, with the low bit of the retained half breaking ties.
    expected = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    result = bf(x)
    assert result.dtype == np.float32 and result.shape == u.shape
    np.testing.assert_array_equal(result.view(np.uint32), expected)
    assert not np.shares_memory(result, x)
    result.fill(0)
    assert x.tobytes() == original


def test_bf():
    hi = np.arange(65536, dtype=np.uint32)
    lo = np.array([0, 1, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF], dtype=np.uint32)
    words = ((hi[:, None] << 16) | lo).view(np.float32)
    check(words)
    words.setflags(write=False)
    check(words[::-1, ::-1])
    # At a halfway point each odd retained half increments, with unsigned wrap.
    expected = ((hi + (hi & 1)) << 16)
    np.testing.assert_array_equal(bf(words[:, 4]).view(np.uint32), expected)
    check(np.arange(90, dtype=np.float64).reshape(5, 3, 6).transpose(1, 0, 2))
    check(np.empty((0, 8), dtype=np.float32))
    print(f"Checked {words.size} words [M] and all halfway cases.")


if __name__ == "__main__":
    test_bf()
