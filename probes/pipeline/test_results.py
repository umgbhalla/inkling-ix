"""Small CPU fixtures for the offline statistics. Run with python3 -B test_results.py."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from audit import audit, middle_dip, summarize
from results import compare, read
from series import ARMS, plan, run_one


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "raw").mkdir()
        (self.root / "gold").mkdir()
        (self.root / "gold/he0.ids").write_text("1 2 3 4 5 6\n")

    def put(self, name, text, clean=1):
        path = self.root / "raw" / f"ixpp-{name}.out"
        path.write_text(text)
        path.with_suffix(".meta").write_text(f"probe=case run=1 clean={clean} reasons=fixture\n")
        return path

    def test_zip_includes_short_and_extra_output(self):
        self.assertEqual(compare([4, 5], [4, 6, 7]), [(1, 6, 5), (2, 7, None)])
        self.assertEqual(compare([4, 5], [4]), [(1, None, 5)])

    def test_flag_only_interior_dips(self):
        def dip(loads):
            path = self.root / "test.trace"
            path.write_text("".join(f"{i} 0 {u} 0\n" for i, u in enumerate(loads)))
            return middle_dip(path)
        self.assertFalse(dip([0, 95, 92, 1]))
        self.assertFalse(dip([0, 95, 47, 83, 0]))
        self.assertTrue(dip([0, 97, 1, 95, 1]))

    def test_time_weighting_and_overlap(self):
        rows = [dict(decoded=n, output=n + 1, wall=ms, gpu=0.9*ms, checks=n, ticks=n+2, guesses=n,
                     joint=n-2, guess_ms=ms*0.88, check_ms=ms*0.91, exact=True) for n, ms in [(6, 60), (12, 240)]]
        rate = summarize(rows)
        self.assertEqual(rate["tok_s"], 60)
        self.assertEqual(rate["wall_ms"], 300)
        self.assertEqual(rate["joint"], 14)
        self.assertAlmostEqual(rate["residual_ms_tok"], 30 / 18)
        self.assertAlmostEqual(rate["tok_tick"], 18 / 22)

    def test_native_and_selection(self):
        ids = "1 2 3 4 5 6\n"
        text = ("prompt 9 tokens in 0.20 s | decode 5 tokens: 100.0 tok/s, 10.00 ms wall, "
                "9.50 ms GPU per token | 1 copy steps kept 2 of 2 guesses | 1 neural steps kept 1 of 7 guesses, "
                "0 prepared, 14.8 ms each, encoding 1.1 ms\n")
        self.put("r-he0-dflash2-a1", text + "1 7 3 4 5 6\n", clean=0)
        self.put("r-he0-dflash2-a2", ids + text)
        self.put("r-he0-dflash2-a3", text + ids)
        attempts, summary, delta, _ = audit(self.root, self.root / "report")
        self.assertEqual([r["use"] for r in attempts], [False, True, False])
        self.assertEqual(len(delta), 1)
        self.assertEqual(summary[0]["checks"], 2)
        self.assertEqual(summary[0]["target_rows"], 11)
        self.assertEqual(summary[0]["body_visits"], 11 * 48)
        self.assertIsNone(summary[0]["tok_tick"])
        self.assertEqual(summary[0]["tok_s"], 100)
        self.assertEqual(summary[0]["guesses"], 1)
        self.assertEqual(summary[0]["tok_check"], 2.5)

    def test_scalar_and_diagnostic(self):
        text = "prompt 12 tokens in 0.24 s | decode 5 tokens: 51.0 tok/s, 19.60 ms wall, 18.40 ms GPU per token\n"
        extra = dict(decodeMS=98.123, gpuMS=92.002, checkCalls=0, plain=5, lookupMS=0)
        path = self.put("d-he0-plain-a1", text + "1 2 3 4 5 6\nstate hash\n" + json.dumps(extra))
        self.assertEqual(read(path)["wall"], 98.123)
        self.assertEqual(read(path)["state"], "hash")
        self.assertEqual(read(path)["checks"], 5)
        self.assertEqual(read(path)["body_visits"], 5 * 48)

    def test_order_and_scope(self):
        arms = [r["arm"] for r in plan("he")]
        self.assertEqual(arms, (ARMS + ARMS[::-1]) * 2)
        with self.assertRaises(ValueError):
            list(plan("long"))
        remaining = list(plan("long", ["plain"]))
        self.assertTrue(all(r["stop"] == 200006 for r in remaining))
        self.assertEqual([r["prompt"] for r in remaining],
                         ["s0", "s1", "s2", "s4", "s5", "s6", "s8", "s9", "s10"])

    def test_heat_exclusion_and_state_mismatch_are_both_visible(self):
        timing = "prompt 12 tokens in 0.10 s | decode 5 tokens: 50.0 tok/s, 20.00 ms wall, 18.00 ms GPU per token\n"
        transcript = timing + "1 2 3 4 5 6\n"
        self.put("g-he0-plain-a1", transcript + "state reference\n")
        self.put("g-he0-dflash2-a1", transcript + "state other\n")
        guard = self.put("g-he0-dflash2-a2", transcript + "state reference\n")
        (self.root / "rejected").mkdir()
        for path in guard.parent.glob(guard.stem + ".*"):
            path.rename(self.root / "rejected" / path.name)
        attempts, _, mismatches, _ = audit(self.root, self.root / "report")
        self.assertFalse(mismatches)
        self.assertEqual(sum(not r["guard"] for r in attempts), 1)
        self.assertEqual(sum(r["state_equal"] is False for r in attempts), 1)
        self.assertFalse(any(r["use"] for r in attempts if not r["guard"]))

    def test_invalid_sweep_history_is_rejected(self):
        rec = dict(ids=[12, 13, 14], depth=1, times={},
                   counts=dict(checkCalls=2, restart=1, fallback=0, ticks=5))
        path = self.put("r-he0-wavefront-coda-a1", json.dumps(rec))
        with self.assertRaisesRegex(ValueError, "unaccounted sweeps"):
            read(path)

    def test_later_plain_attempt_cannot_replace_reference_state(self):
        transcript = ("prompt 12 tokens in 0.10 s | decode 5 tokens: 50.0 tok/s, "
                      "20.00 ms wall, 18.00 ms GPU per token\n1 2 3 4 5 6\n")
        self.put("g-he0-plain-a1", transcript + "state original\n")
        self.put("g-he0-plain-a2", transcript + "state changed\n")
        self.put("g-he0-dflash2-a1", transcript + "state original\n")
        rows, _, _, _ = audit(self.root, self.root / "report")
        broken = [r["run"] for r in rows if r["state_equal"] is False]
        self.assertEqual(broken, ["ixpp-g-he0-plain-a2"])

    def test_busy_queue_is_recorded_and_resumed_without_a_duplicate_measurement(self):
        item = next(plan("he"))
        def fake(a):
            if a.tag.endswith("-a1"):
                raise subprocess.CalledProcessError(3, ["ixprobe"])
            return self.put(a.tag, "prompt 12 tokens in 0.10 s | decode 5 tokens: "
                            "50.0 tok/s, 20.00 ms wall, 18.00 ms GPU per token\n1 2 3 4 5 6\n")
        with patch("trial.run", side_effect=fake) as run, patch("builtins.print"):
            run_one(self.root, "he", "r", item, 2)
            run_one(self.root, "he", "r", item, 2)
        self.assertEqual(run.call_count, 2)
        attempts, _, _, _ = audit(self.root, self.root / "report")
        self.assertEqual(len(attempts), 1)
        self.assertTrue(attempts[0]["use"])
        self.assertIn("lease timeout", (self.root / "report/blocked.csv").read_text())


if __name__ == "__main__":
    unittest.main()
