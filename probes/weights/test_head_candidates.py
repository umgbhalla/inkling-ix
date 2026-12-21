import unittest

import numpy as np

from head_candidates import candidates


class HeadCandidatesTest(unittest.TestCase):
    def test_ties_and_missed_winner(self):
        scores = np.array([[3, 1, 0], [1, 2, 2]], dtype=np.float32)
        errors = np.array([1, 1, 0], dtype=np.float32)
        counts, ok = candidates(scores, errors, [1, 2])
        np.testing.assert_array_equal(counts, [2, 3])
        self.assertIs(ok, True)
        self.assertIs(candidates(scores, errors, [2, 1])[1], False)

    def test_matches_per_row_screen(self):
        rng = np.random.default_rng(0)
        for rows, cols in [(1, 1), (7, 31), (24, 257)]:
            scores = rng.standard_normal((rows, cols), dtype=np.float32)
            errors = rng.random(cols, dtype=np.float32)
            winners = rng.integers(cols, size=rows)
            expected = [row + errors >= max(row - errors) for row in scores]
            counts, ok = candidates(scores, errors, winners)
            np.testing.assert_array_equal(counts, [sum(row) for row in expected])
            self.assertEqual(ok, all(row[w] for row, w in zip(expected, winners)))
