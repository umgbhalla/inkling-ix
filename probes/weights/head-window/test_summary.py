"""Reject runs whose round counts, comparisons or orders are suspect."""
from pathlib import Path
import unittest

from summary import parse
from step_summary import paired


class Measurements(unittest.TestCase):
    def setUp(self):
        self.text = Path(__file__).with_name("forward.txt").read_text()

    def test_controls(self):
        short, _ = parse(self.text, 4)
        long, _ = parse(self.text, 8)
        self.assertEqual(short, long[:4])

    def test_bad_samples(self):
        for old, new in [
            ("clean=1", "clean=0"),
            ("tokens=4 round=0", "tokens=4 round=99"),
            ("tokens=4 round=0", "tokens=4 round=1"),
            ("tokens=4 round=0", "omitted"),
            ("path=linear", "path=engine"),
            ("gpu_us=", "gpu_us=-"),
            ("tokens=4 logits=800232", "tokens=4 logits=1"),
            ("logits_ids_padding_match", "mismatch"),
        ]:
            with self.subTest(old=old, new=new):
                self.assertIn(old, self.text)
                with self.assertRaises(ValueError):
                    parse(self.text.replace(old, new, 1), 4)


class Steps(unittest.TestCase):
    def setUp(self):
        self.text = (Path(__file__).parent / "steps" / "v4-packed-new.txt").read_text()

    def test_both_orders(self):
        for width in (4, 8):
            for layout in ("linear", "packed"):
                for first in ("base", "new"):
                    file = Path(__file__).parent / "steps" / f"v{width}-{layout}-{first}.txt"
                    _, values = paired(file.read_text(), layout, width, first)
                    self.assertEqual(len(values["GPU"]), 12)
                    self.assertEqual(len(values["Wall"]), 12)

    def test_bad_runs(self):
        for old, new in [
            ("clean=1", "clean=0"),
            ("leases=cpu,gpu,mem", "leases=gpu"),
            ("-packed-new-", "-packed-base-"),
            ("Prepared dispatches 14", "Prepared dispatches 13"),
            ("Matched 14", "Matched 12"),
            ("head table true", "head table false"),
            ("GPU ms [M] ", "GPU ms [M] nan "),
            ("Wall ms [M] ", "Wall ms [M] -1 "),
            ("Median GPU change, second minus first +0.", "Median GPU change, second minus first +6."),
        ]:
            with self.subTest(old=old, new=new):
                self.assertIn(old, self.text)
                with self.assertRaises(ValueError):
                    paired(self.text.replace(old, new, 1), "packed", 4, "new")


if __name__ == "__main__":
    unittest.main()
