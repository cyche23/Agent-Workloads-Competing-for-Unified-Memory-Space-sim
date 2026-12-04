import csv
import tempfile
import unittest
from pathlib import Path

from sim.latency_plot import TraceLatency, read_latencies


class TraceLatencyTests(unittest.TestCase):
    def test_means_weight_completed_trace_replays_equally(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = [root / "sample0", root / "sample1"]
            rows = [
                [
                    ("burst", 2, "burst/n2/seed0/fixed90", "completed", 3),
                    ("burst", 2, "burst/n2/seed0/fixed90", "memory_limit", 100),
                    ("burst", 2, "burst/n2/seed0/shared", "completed", 0),
                    ("burst", 2, "burst/n2/seed0/shared", "completed", 4),
                    ("burst", 2, "burst/n2/seed0/fixed50", "memory_limit", 4),
                    ("staggered", 2, "staggered/n2/seed0/shared", "completed", 12),
                ],
                [
                    ("burst", 2, "burst/n2/seed0/fixed90", "completed", 6),
                    ("burst", 2, "burst/n2/seed0/fixed90", "completed", 9),
                    ("burst", 4, "burst/n4/seed0/shared", "completed", 8),
                ],
            ]
            for run, sample in zip(runs, rows):
                run.mkdir()
                with (run / "agents.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("scenario", "concurrency", "case_id", "outcome", "e2e_s"))
                    writer.writerows(sample)

            self.assertEqual(read_latencies(runs), {
                "burst": {
                    (2, "fixed90"): TraceLatency(6, 3, 4),
                    (2, "shared"): TraceLatency(2, 2, 2),
                    (2, "fixed50"): TraceLatency(None, 0, 1),
                    (4, "shared"): TraceLatency(8, 1, 1),
                },
                "staggered": {(2, "shared"): TraceLatency(12, 1, 1)},
            })
