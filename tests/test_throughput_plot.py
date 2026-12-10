import csv
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from sim.bar_plot import BarSummary, grouped_bar_figure
from sim.latency_plot import TraceLatency, latency_figure
from sim.throughput_plot import read_throughputs


ROOT = Path(__file__).resolve().parents[1]
CASE = "burst/n2/seed0/shared"


def run_row(case=CASE, *, duration=10, rounds=8, completed=2, fingerprint="aaa"):
    return {
        "scenario": "burst", "concurrency": 2, "case_id": case,
        "makespan_s": duration, "rounds_executed": rounds,
        "completed": completed, "submitted": 2,
        "workload_name": "fixture", "workload_fingerprint": fingerprint,
        "tool_calls_executed": 100,
    }


def event(case, kind, **fields):
    return {"case_id": case, "event": kind, **fields}


def tool_events(case=CASE, count=3):
    return [event(case, "case_start"), *[
        row for turn in range(count) for row in (
            event(case, "tool_start", call_count=5, turn=turn),
            event(case, "tool_finish", turn=turn),
        )
    ], event(case, "drained")]


class ThroughputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_run(self, name, rows, events):
        run = self.root / name
        run.mkdir()
        with (run / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(run_row()))
            writer.writeheader()
            writer.writerows(rows)
        with gzip.open(run / "events.jsonl.gz", "wt", encoding="utf-8") as stream:
            for row in events:
                stream.write(json.dumps(row) + "\n")
        return run

    def test_rates_average_runs_equally_and_count_tool_rounds(self):
        seed1 = "burst/n2/seed1/shared"
        first = self.write_run("first", [run_row(completed=1), run_row(seed1, duration=20)],
                               tool_events(count=3) + tool_events(seed1, count=2))
        second = self.write_run("second", [run_row(duration=40, rounds=16, completed=0)],
                                tool_events(count=4))
        inference, tools = read_throughputs([first, second])
        panel = "burst / fixture [aaa]"
        self.assertAlmostEqual(inference[panel][2, "shared"].mean, (0.8 + 0.4 + 0.4) / 3)
        self.assertEqual((inference[panel][2, "shared"].completed,
                          inference[panel][2, "shared"].submitted), (3, 6))
        self.assertAlmostEqual(tools[panel][2, "shared"].mean, (0.3 + 0.1 + 0.1) / 3)
        self.assertEqual((tools[panel][2, "shared"].completed,
                          tools[panel][2, "shared"].submitted), (3, 6))

    def test_recipes_and_legacy_results_are_separate(self):
        runs = [self.write_run(str(index), [run_row(rounds=rounds, fingerprint=fingerprint)],
                               tool_events())
                for index, (fingerprint, rounds) in enumerate((("aaa", 2), ("aaa", 6),
                                                               ("bbb", 100), ("", 9)))]
        inference, tools = read_throughputs(runs)
        self.assertEqual(inference["burst / fixture [aaa]"][2, "shared"], BarSummary(0.4, 4, 4))
        self.assertEqual(inference["burst / fixture [bbb]"][2, "shared"], BarSummary(10, 2, 2))
        self.assertEqual(inference["burst"][2, "shared"], BarSummary(0.9, 2, 2))
        self.assertEqual(list(inference), list(tools))

    def test_zero_steps_and_zero_duration(self):
        zero = "burst/n2/seed0/fixed50"
        rows = [run_row(rounds=0, completed=0), run_row(zero, duration=0, rounds=0, completed=0)]
        run = self.write_run("zero", rows, tool_events(count=0) + tool_events(zero, count=0))
        for panels in read_throughputs([run]):
            self.assertEqual(panels["burst / fixture [aaa]"][2, "shared"], BarSummary(0, 0, 2))
            self.assertEqual(panels["burst / fixture [aaa]"][2, "fixed50"], BarSummary(None, 0, 2))
        valid = self.write_run("valid", [run_row(duration=20)], tool_events(count=4))
        for panels, expected in zip(read_throughputs([run, valid]), (0.2, 0.1)):
            # Positive-duration zero-step samples still contribute to the mean.
            self.assertEqual(panels["burst / fixture [aaa]"][2, "shared"], BarSummary(expected, 2, 4))
        invalid = self.write_run("undefined", [run_row(duration=0, rounds=0, completed=0)],
                                 tool_events(count=0))
        for panels, expected in zip(read_throughputs([invalid, valid]), (0.4, 0.2)):
            self.assertEqual(panels["burst / fixture [aaa]"][2, "shared"], BarSummary(expected, 2, 4))

    def test_missing_or_incomplete_logs_do_not_become_zero_throughput(self):
        cases = [([], "missing complete event logs"),
                 ([event(CASE, "case_start")], "missing complete event logs"),
                 ([event(CASE, "drained")], "outside an active case"),
                 (tool_events() + [event(CASE, "case_start")], "duplicate case header")]
        for index, (events, message) in enumerate(cases):
            with self.subTest(events=events):
                run = self.write_run(str(index), [run_row()], events)
                with self.assertRaisesRegex(ValueError, message):
                    read_throughputs([run])
        (run / "events.jsonl.gz").unlink()
        with self.assertRaises(FileNotFoundError):
            read_throughputs([run])

    def test_corrupt_event_logs_raise_actionable_errors(self):
        run = self.write_run("corrupt", [run_row()], tool_events())
        log = run / "events.jsonl.gz"
        data = log.read_bytes()
        log.write_bytes(data[:-8])
        with self.assertRaisesRegex(ValueError, "truncated event log"):
            read_throughputs([run])
        with gzip.open(log, "wt", encoding="utf-8") as stream:
            stream.write("invalid json\n")
        with self.assertRaisesRegex(ValueError, "invalid event row"):
            read_throughputs([run])

    def test_invalid_csv_inputs(self):
        for index, changes in enumerate(({"makespan_s": -1}, {"makespan_s": "nan"},
                                          {"rounds_executed": -1}, {"rounds_executed": ""},
                                          {"completed": 3})):
            with self.subTest(changes=changes):
                run = self.write_run(str(index), [{**run_row(), **changes}], tool_events())
                with self.assertRaisesRegex(ValueError, "invalid throughput metrics"):
                    read_throughputs([run])
        run = self.write_run("empty", [], [])
        with self.assertRaisesRegex(ValueError, "no runs to plot"):
            read_throughputs([run])
        (run / "runs.csv").write_text("case_id\nexample\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing throughput columns"):
            read_throughputs([run])
        run = self.write_run("duplicates", [run_row(), run_row()], tool_events())
        with self.assertRaisesRegex(ValueError, "unique"):
            read_throughputs([run])

    @unittest.skipUnless(find_spec("matplotlib"), "requires requirements-viz.txt")
    def test_cli_creates_two_figures_and_rejects_existing_output(self):
        run = self.write_run("cli", [run_row()], tool_events())
        out = self.root / "plots"
        command = [sys.executable, "-m", "sim", "plot-throughput", "--run", str(run),
                   "--run", str(run), "--out", str(out)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({path.name for path in out.iterdir()},
                         {"inference_throughput.png", "tool_throughput.png"})
        for path in out.iterdir():
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)

    @unittest.skipUnless(find_spec("matplotlib"), "requires requirements-viz.txt")
    def test_shared_layout_preserves_latency_and_marks_undefined_rates(self):
        groups = {(2, "shared"): BarSummary(0.8, 1, 2),
                  (4, "shared"): BarSummary(0, 0, 4),
                  (2, "fixed50"): BarSummary(None, 0, 2)}
        latency = latency_figure({"burst": {
            key: TraceLatency(value.mean, value.completed, value.submitted)
            for key, value in groups.items()
        }})
        throughput = grouped_bar_figure({"burst": groups}, title="Throughput",
                                        ylabel="Request throughput (steps/s)")
        self.assertEqual(tuple(latency.get_size_inches()), tuple(throughput.get_size_inches()))
        left, right = latency.axes[0], throughput.axes[0]
        self.assertEqual([bar.get_height() for bar in right.patches], [0.8, 0])
        self.assertEqual([bar.get_facecolor() for bar in left.patches],
                         [bar.get_facecolor() for bar in right.patches])
        self.assertEqual([label.get_text() for label in right.get_xticklabels()], ["2", "4"])
        self.assertIn("N/A\n0/2", [label.get_text() for label in right.texts])
        self.assertIn("0.8\n1/2", [label.get_text() for label in right.texts])
        self.assertIn("Request throughput (steps/s)", [label.get_text() for label in throughput.texts])
