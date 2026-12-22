"""Exercise failure paths with one of the checked-in measurement logs."""
from pathlib import Path
import unittest

from summary import parse


class Logs(unittest.TestCase):
    def setUp(self):
        self.text = Path(__file__).with_name("dense-forward.txt").read_text()

    def test_complete(self):
        info, samples = parse(self.text)
        self.assertEqual(info["pool"], "dense")
        self.assertEqual(len(samples), 12)

    def test_invalid(self):
        cases = [
            ("clean=1", "clean=0"),
            ("words=65536", "words=65535"),
            ("gemv_mismatches=0", "gemv_mismatches=1"),
            ("round=0", "round=12"),
            ("round=0", "round=1"),
            ("path=mapped", "path=engine"),
            ("gpu_us=", "gpu_us=-"),
            ("round=0", "missing=0"),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                self.assertIn(old, self.text)
                with self.assertRaises(ValueError):
                    parse(self.text.replace(old, new, 1))


if __name__ == "__main__":
    unittest.main()
