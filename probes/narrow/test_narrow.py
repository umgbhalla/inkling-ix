"""Offline checks for the tile indexing and interval accounting used in the study."""

import itertools
from pathlib import Path
import tempfile
import unittest
from functools import lru_cache

from analyze import analyze, profile, read, routes
from bound import COST, DRAFT, MODES, schedule


class NarrowTests(unittest.TestCase):
    def fixture(self, folder, name, *, clean=1):
        d = Path(folder) / "raw"
        d.mkdir(exist_ok=True)
        p = d / f"ixnv-{name}.out"
        p.with_suffix(".meta").write_text(
            f"probe={p.stem} run=1 clean={clean} reasons=sample\non_ac=1\nleases=cpu,gpu,mem\n"
        )
        p.with_suffix(".therm").write_text("0.0 0 0\n")
        rows = ["setup Apple M4 Max 136 263 true 0 ab"]
        for phase in ("warm", "timed", "audit"):
            for arm in ("base", "fold"):
                if phase == "timed":
                    wall = 10 if arm == "base" else (9 if clean else 50)
                    for j in range(2):
                        rows.append(f"time 4 {arm} {j} {wall} 8 1")
                else:
                    rows.append(f"state 4 {arm} {phase} {'a' * 64} 20,21,32,34")
        p.write_text("\n".join(rows + ["finished"]) + "\n")
        return p

    def test_clean_pair_accounting_excludes_dirty_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            self.fixture(d, "ok")
            self.fixture(d, "dirty", clean=0)
            runs, summary = analyze(Path(d))
            self.assertEqual(len(runs), 2)
            best = next(r for r in summary if r["arm"] == "fold")
            self.assertEqual((best["n"], best["blocks"]), (2, 1))
            self.assertAlmostEqual(best["wall_saved"], 10.0)
            self.assertEqual(best["gpu_saved"], 0.0)

    def test_reject_missing_or_invalid_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.fixture(d, "a")
            original = path.read_text()
            for bad in [
                original.replace("a" * 64, "b" * 64, 1),
                original.replace("time 4 fold 1 9 8 1\n", ""),
                original.replace("9 8 1", "nan 8 1"),
                original.replace("finished", ""),
                original.replace("true", "false"),
            ]:
                with self.assertRaises(ValueError):
                    path.write_text(bad)
                    read(path)
            path.write_text(original)
            path.with_suffix(".therm").write_text("0.1 1 0\n")
            with self.assertRaises(ValueError):
                read(path)

    def test_future_oracle_against_exhaustive_schedules(self):
        # At most four draft-ready cursors. Exhaust every first-hit pattern.
        for prefix in itertools.product((0, 1, 3, 7), repeat=4):
            hits = prefix + (0,) * 7
            trace = [(r, [0.8] * 7) for r in hits]

            @lru_cache(None)
            def brute(i):
                if i == len(hits):
                    return 0
                values = [COST[0] + brute(i + 1)]
                if len(hits) - i >= 8:
                    for k in range(8):
                        values.append(DRAFT + COST[k] + brute(i + 1 + min(k, hits[i])))
                return min(values)

            best = schedule(trace, "optimal")[0]
            self.assertEqual(best, brute(0))
            values = {name: schedule(trace, name)[0] for name in MODES}
            for name in ("plain", "confidence", "reprice", "fixed", "ratio", "longest"):
                self.assertLessEqual(best, values[name])
            self.assertLessEqual(values["perfect_free"], values["free"])
            self.assertLessEqual(values["perfect_free"], values["perfect"])
            self.assertLessEqual(values["perfect"], best)
            self.assertLessEqual(values["free"], best)

    def test_no_guess_past_terminal_and_zero_choice_still_pays(self):
        trace = [(0, [0.0] * 7)] * 8
        self.assertEqual(schedule(trace, "confidence")[0], 8 * COST[0] + DRAFT)
        self.assertEqual(schedule(trace, "optimal")[0], 8 * COST[0])
        for mode in MODES:
            self.assertEqual(schedule(trace[:7], mode)[0], 7 * COST[0])
        self.assertEqual(schedule(trace, "perfect_free")[0], COST[-1])

    def test_all_short_presence_masks(self):
        for width in range(2, 9):
            for mask in range(1 << width):
                users = [i for i in range(width) if mask >> i & 1]
                counts = [0] * 4
                if users:
                    counts[4 - min(4, len(users))] += 1
                if len(users) > 4:
                    counts[8 - len(users)] += 1
                jobs = {}
                padded = {}
                for k, token in enumerate(users):
                    place = k % 4
                    size = min(4, len(users) - (k - place))
                    key = (4 - size, int(k >= 4 and size == 4))
                    writes = jobs.setdefault(key, [])
                    self.assertEqual(place, len(writes))
                    writes.append(token)
                    end = 16 if place + 1 == size else place + 1
                    slots = padded.setdefault(key, [None] * 16)
                    for dst in range(place, end):
                        self.assertIsNone(slots[dst])
                        slots[dst] = token
                for key, items in jobs.items():
                    self.assertEqual(padded[key], items + [items[-1]] * (16 - len(items)))
                self.assertEqual(list(itertools.chain(*jobs.values())), users)
                for arm, count in enumerate(counts):
                    self.assertEqual(sum(t == arm for t, _ in jobs), count)
                    for j in range(count):
                        self.assertEqual(len(jobs[arm, j]), 4 - arm)
                self.assertEqual(
                    list(jobs.values()), [users[j : j + 4] for j in range(0, len(users), 4)]
                )

    def test_overlaps_not_added(self):
        p = profile(
            [(1, 101, "gemm_step"), (75, 156, "projection_up,expert_nvfp4_2"), (181, 201, "head_pick")]
        )
        self.assertAlmostEqual(p["union_ms"], 175 / 1e6)
        self.assertAlmostEqual(p["span_ms"], 200 / 1e6)

    def test_invalid_routes_and_four_user_split(self):
        rows = {v: list(range(8)) * 8 for v in range(48)}
        r = routes(rows, 8)
        self.assertEqual(r["jobs"], {4: 48 * 8 * 2})
        self.assertEqual(r["distinct_per_visit"], 8)
        unit = (44 * 4_478_984 + 4 * 8_211_456) * 8
        self.assertEqual(r["estimates"]["visit_bytes"], unit)
        self.assertEqual(r["estimates"]["tile_bytes"], 2 * unit)
        self.assertEqual(r["estimates"]["dot_ops"], 48 * 8 * 8 * 2 * 2304 * (2304 + 1152))
        self.assertEqual(r["layer_experts"], 24 * 8)
        self.assertEqual(r["repeat_visit_share"], 1)
        self.assertEqual(r["same_token_share"], 1)
        rows[40][1] = 0
        with self.assertRaises(ValueError):
            routes(rows, 8)

    def test_same_experts_can_change_tokens_between_passes(self):
        rows = {v: list(range(16)) for v in range(48)}
        for visit in range(18, 30):
            rows[visit] = rows[visit][8:] + rows[visit][:8]
        parsed = routes(rows, 2)
        self.assertEqual(parsed["repeat_visit_share"], 1)
        self.assertEqual(parsed["same_token_share"], 0)
        self.assertEqual(parsed["layer_experts"], 24 * 16)


if __name__ == "__main__":
    unittest.main()
