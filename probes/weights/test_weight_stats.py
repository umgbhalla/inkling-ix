import unittest

import numpy as np

from weight_stats import bf16_histograms


class WeightStatsTest(unittest.TestCase):
    def test_bf16_histograms(self):
        rng = np.random.default_rng(12)
        cases = [
            np.array([], dtype=np.uint16),
            np.arange(65536, dtype=np.uint16),
            np.array([0, 0x8000, 0x7F80, 0xFFFF, 0x7FC0, 0x7FC0], dtype=np.uint16),
            rng.integers(65536, size=131071, dtype=np.uint16)[::2],
        ]
        for words in cases:
            with self.subTest(length=len(words)):
                exp, joint = bf16_histograms(words)
                np.testing.assert_array_equal(
                    exp, np.bincount((words >> 7) & 255, minlength=256)
                )
                np.testing.assert_array_equal(joint, np.bincount(words, minlength=65536))
