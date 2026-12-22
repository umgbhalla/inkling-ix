import copy
import unittest

from cases import COUNT, cases
from check import fingerprint
from state import compare_states, target_bytes


def digests(sizes):
    return [f"{n}:" + "a" * 64 for n in sizes]


class StateControl(unittest.TestCase):
    def setUp(self):
        self.case = cases()["p4096"]
        self.gold = tuple(range(COUNT))
        end = len(self.case.reread)
        last = end + COUNT - 1
        self.fresh = dict(case=self.case.name, mode="fresh", capacity=end + COUNT, chunk=256, ids=list(self.gold), first=0,
                          cursor=last, prompt_hash=fingerprint(self.case), prompt=digests(target_bytes(end)),
                          committed=digests(target_bytes(last)), draft=digests([3 * 2 * 1023 * 2048])[0],
                          pending=0, guesses=list(range(7)), confidence_bits=[0x3f000000] * 7)
        self.kept = dict(copy.deepcopy(self.fresh), mode="redhat", capacity=16384, resumed=[],
                         before=digests(target_bytes(self.case.cursor)))

    def test_same_state_across_capacities(self):
        compare_states(self.case, self.gold, self.fresh, self.kept)

    def test_changes_without_output_changes(self):
        for key in ("prompt", "committed", "draft"):
            for i in range(1 if key == "draft" else 3):
                altered = copy.deepcopy(self.kept)
                if key == "draft":
                    altered[key] = altered[key][:-1] + "b"
                else:
                    altered[key][i] = altered[key][i][:-1] + "b"
                with self.subTest(key=key, i=i), self.assertRaisesRegex(ValueError, key):
                    compare_states(self.case, self.gold, self.fresh, altered)
        for key in ("guesses", "confidence_bits"):
            altered = copy.deepcopy(self.kept)
            altered[key][-1] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                compare_states(self.case, self.gold, self.fresh, altered)

    def test_draft_mode_and_cursor(self):
        for pending in (-2, 512):
            with self.subTest(pending=pending), self.assertRaisesRegex(ValueError, "cursor"):
                compare_states(self.case, self.gold, self.fresh, dict(self.kept, pending=pending))
        with self.assertRaisesRegex(ValueError, "unexpected drafter"):
            compare_states(self.case, self.gold, self.fresh, dict(self.kept, mode="copy"))

    def test_both_sides_omit_a_row(self):
        for record in (self.kept, self.fresh):
            record["prompt"][0] = digests([target_bytes(len(self.case.reread))[0] - 2048])[0]
        with self.assertRaisesRegex(ValueError, "bytes"):
            compare_states(self.case, self.gold, self.fresh, self.kept)


if __name__ == "__main__":
    unittest.main()
