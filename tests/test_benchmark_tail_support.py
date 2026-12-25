"""Research controls for measured frame samples (not hardware claims)."""
import unittest
from unittest.mock import patch
from benchmarks.bench_throughput import benchmark_resolution

class FrameTailControls(unittest.TestCase):
    def test_frame_stall_not_hidden_in_batch_average(self):
        clock=[0,.001,.001,.002,.002,.102]
        with patch("benchmarks.bench_throughput.time.perf_counter",side_effect=clock):
            row=benchmark_resolution(16,12,num_runs=3)
        self.assertEqual(row["sample_count"],3)
        self.assertAlmostEqual(row["max_time_ms"],100)
        self.assertAlmostEqual(row["avg_time_ms"],34)
        self.assertAlmostEqual(row["iid_max_p99_coverage"],1-.99**3)
        self.assertFalse(row["iid_max_covers_p99_at_95pct"])
    def test_invalid_repetition_count(self):
        for value in (0,-1,True,1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                benchmark_resolution(16,12,num_runs=value)
