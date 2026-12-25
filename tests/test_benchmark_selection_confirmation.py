import unittest

from benchmarks.selection_confirmation import benchmark_selection_audit


class BenchmarkSelectionTests(unittest.TestCase):
    def test_frozen_winner_reverses_on_independent_batches(self):
        dev = {"base": {"a": [10,10], "b": [10]}, "fast": {"a": [3]*10, "b": [9]},
               "other": {"a": [7], "b": [7]}}
        hold = {"base": {"c": [10], "d": [10]}, "fast": {"c": [12], "d": [12]},
                "other": {"c": [1], "d": [1]}}
        r = benchmark_selection_audit(dev, hold, baseline="base")
        self.assertEqual(r["selected"], "fast")
        self.assertEqual(r["selection_ms_saved"], 4)
        self.assertEqual(r["confirmation_ms_saved"], -2)
        self.assertEqual(r["selection_optimism_ms"], 6)

    def test_fail_closed_on_reuse_misalignment_and_nonfinite(self):
        dev = {"base": {"a": [10]}, "fast": {"a": [5]}}
        for hold in ({"base": {"a": [10]}, "fast": {"a": [10]}},
                     {"base": {"b": [10]}, "fast": {"c": [10]}},
                     {"base": {"b": [10]}, "fast": {"b": [float("inf")]}}):
            with self.assertRaises(ValueError):
                benchmark_selection_audit(dev, hold, baseline="base")
