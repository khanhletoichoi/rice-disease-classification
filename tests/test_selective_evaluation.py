"""Pure metric/protocol tests; no trained checkpoint or external packages needed."""
import unittest
from app.evaluate_selective import Observation, select_threshold, summarize


class SelectiveEvaluationTests(unittest.TestCase):
    def test_policies_and_denominators(self):
        rows = [
            Observation(0, 0, .9, True, 1, 2, 3),
            Observation(1, 0, .6, True, 1, 2, 3),
            Observation(1, 1, .99, False, 1, 2, 3),
            Observation(2, 2, .7, True, 1, 2, 3),
        ]
        baseline = summarize(rows, "baseline")
        quality = summarize(rows, "quality_only")
        selective = summarize(rows, "quality_confidence", .7)
        self.assertEqual(baseline["accepted"], 4)
        self.assertEqual(baseline["wrong_per_all"], .25)
        self.assertEqual(quality["accepted"], 3)
        self.assertAlmostEqual(quality["wrong_per_accepted"], 1/3)
        self.assertEqual(selective["accepted"], 2)
        self.assertEqual(selective["coverage"], .5)
        self.assertEqual(selective["wrong_per_all"], 0)
        self.assertAlmostEqual(selective["macro_f1_accepted"], 2/21)
        self.assertAlmostEqual(quality["estimated_mean_ms"], 5.25)
        self.assertEqual(baseline["estimated_mean_ms"], 4)

    def test_empty_accepted_is_not_perfect(self):
        r = summarize([Observation(0, 0, .6, False)], "quality_confidence", .7)
        self.assertEqual(r["coverage"], 0)
        self.assertIsNone(r["macro_f1_accepted"])
        self.assertIsNone(r["accuracy_accepted"])
        self.assertIsNone(r["wrong_per_accepted"])

    def test_select_only_validation_with_floor_and_deterministic_tie(self):
        rows = [Observation(i, i, .9, True) for i in range(9)]
        rows.append(Observation(0, 1, .51, True))
        rows.append(Observation(2, 2, .99, False))
        selected, sweep = select_threshold(rows)
        self.assertEqual(selected, .55)
        self.assertEqual(len(sweep), 10)
        self.assertEqual(sweep[1]["coverage_among_quality_passed"], .9)
        self.assertAlmostEqual(sweep[1]["coverage"], 9/11)

    def test_no_feasible_validation(self):
        with self.assertRaises(ValueError):
            select_threshold([Observation(0, 0, .1, True)])
        with self.assertRaises(ValueError):
            select_threshold([Observation(0, 0, .99, False)])

    def test_invalid_policy_and_threshold(self):
        rows = [Observation(0, 0, .9, True)]
        with self.assertRaises(ValueError):
            summarize(rows, "unknown")
        with self.assertRaises(ValueError):
            summarize(rows, "quality_confidence", float("nan"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
