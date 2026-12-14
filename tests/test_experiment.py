import csv
import gzip
import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from support import ROOT, experiment

from sim.config import (
    ExecutionConfig, GIB, OracleConfig, RunConfig, Sources, TraceGroup, WorkloadConfig, load_config, resolve_config,
)
from sim.experiment import execute, run_experiment
from sim.plan import build_plan as _build_plan
from sim.policies import BELADY_ORACLE
from sim.report import belady_comparison_rows, format_belady_report
from sim.results import ResultWriter
from sim.trace import Round, Trace


def traces() -> tuple[Trace, ...]:
    return (Trace("short", (Round(0, 1),)), Trace("long", (Round(2, 1),)))


def workload() -> WorkloadConfig:
    return WorkloadConfig("fixture", Sources(ROOT / "trace"),
                          (TraceGroup("short", 1, trace_ids=("short",)),
                           TraceGroup("long", 1, trace_ids=("long",))), replacement=True)


def build_plan(config, inputs, quick=False):
    return _build_plan(config, inputs, quick, workload=workload())


class ExperimentTests(unittest.TestCase):
    def test_configuration_defaults_are_shared_by_file_and_api(self):
        with patch("sim.config.os.cpu_count", return_value=32):
            config = load_config(ROOT / "experiment_config.py")
            api = resolve_config(config.experiment)
        self.assertEqual(config, api)
        self.assertEqual(config.execution.workers, 8)
        self.assertEqual(config.oracle.rollouts, 512)

    def test_legacy_config_script_and_explicit_workers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.py"
            path.write_text("from experiment_config import CONFIG as NEW\nCONFIG = NEW.experiment\n")
            config = load_config(path)
        self.assertIsInstance(config, RunConfig)
        explicit = RunConfig(experiment(), execution=ExecutionConfig(2))
        self.assertEqual(resolve_config(explicit).execution.workers, 2)

    def test_configuration_errors_identify_the_setting(self):
        invalid = (
            (replace(OracleConfig(), rollouts=0), ExecutionConfig(), "oracle.rollouts"),
            (replace(OracleConfig(), rollouts=True), ExecutionConfig(), "oracle.rollouts"),
            (replace(OracleConfig(), bound="other"), ExecutionConfig(), "oracle.bound"),
            (replace(OracleConfig(), solve_s=float("nan")), ExecutionConfig(), "oracle.solve_s"),
            (replace(OracleConfig(), solve_s="20"), ExecutionConfig(), "oracle.solve_s"),
            (OracleConfig(), ExecutionConfig(0), "execution.workers"),
            (OracleConfig(), ExecutionConfig(True), "execution.workers"),
        )
        for oracle, execution, message in invalid:
            with self.subTest(setting=message), self.assertRaisesRegex(ValueError, message):
                resolve_config(RunConfig(experiment(), oracle, execution))
        with self.assertRaisesRegex(ValueError, "oracle must be a OracleConfig"):
            resolve_config(RunConfig(experiment(), oracle={}))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.py"
            path.write_text("CONFIG = {}\n")
            with self.assertRaisesRegex(ValueError, "CONFIG as a RunConfig or Experiment"):
                load_config(path)

    def test_plan_resolves_quick_selection_and_effective_workers(self):
        exp = replace(experiment(), concurrency=(2, 3))
        config = RunConfig(exp, OracleConfig(rollouts=16), ExecutionConfig(8))
        quick = build_plan(config, traces(), quick=True)
        self.assertEqual([case.workload_id for case in quick.cases], ["burst/n2/seed0", "burst/n3/seed0"])
        self.assertFalse(quick.evaluate_acceptance)
        self.assertEqual(quick.config.execution.workers, 2)
        self.assertEqual(quick.config.oracle.rollouts, 16)
        self.assertEqual(quick.manifest()["max_search_rollouts"], 32)
        full = build_plan(config, traces())
        self.assertEqual([case.workload_id for case in full.cases], [
            "burst/n2/seed0", "burst/n2/seed1", "burst/n3/seed0", "burst/n3/seed1",
        ])
        self.assertTrue(full.evaluate_acceptance)
        self.assertEqual(full.manifest()["scenario"], "burst")
        self.assertEqual(full.config.execution.workers, 4)
        self.assertEqual(full.workloads(), build_plan(config, traces()).workloads())
        for case in full.cases:
            self.assertTrue(all(arrival.at_ns == 0 for arrival in case.arrivals))
            self.assertEqual(len(case.arrivals), case.concurrency)
            self.assertEqual(sum(case.group_counts.values()), case.concurrency)

    def test_plan_rejects_empty_inputs_and_invalid_profiles(self):
        with self.assertRaisesRegex(ValueError, "at least one trace"):
            build_plan(experiment(), ())
        exp = replace(experiment(), profile=replace(experiment().profile, static_gib=4 / GIB))
        with self.assertRaisesRegex(ValueError, "total DRAM must exceed static memory"):
            build_plan(exp, traces())

    def test_serial_and_parallel_runs_have_identical_metrics_and_events(self):
        config = RunConfig(experiment(), OracleConfig(rollouts=16), ExecutionConfig(1))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            serial_out, parallel_out = root / "serial", root / "parallel"
            serial_out.mkdir()
            parallel_out.mkdir()
            serial = execute(build_plan(config, traces()), ResultWriter(serial_out))
            parallel_config = replace(config, execution=ExecutionConfig(2))
            parallel = execute(build_plan(parallel_config, traces()), ResultWriter(parallel_out))
            self.assertEqual(serial, parallel)
            for name in ("events.jsonl.gz", "oracle_schedules.json"):
                self.assertEqual((serial_out / name).read_bytes(), (parallel_out / name).read_bytes())

    def test_failed_search_preserves_resolved_inputs_and_closes_event_log(self):
        config = RunConfig(experiment(), OracleConfig(rollouts=16), ExecutionConfig(1))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "config.py"
            source.write_text("# failure fixture\n")
            out = root / "run"
            with patch("sim.experiment.load_traces", return_value=(traces(), {})), \
                    patch("sim.experiment.prepare", side_effect=RuntimeError("search failed")):
                with self.assertRaisesRegex(RuntimeError, "search failed"):
                    run_experiment(config, source, out, quick=True, workload=workload())
            saved = json.loads((out / "config.json").read_text())
            self.assertEqual(saved["execution"]["workers"], 1)
            self.assertEqual(saved["oracle"]["rollouts"], 16)
            self.assertEqual(len(json.loads((out / "workloads.json").read_text())), 1)
            self.assertEqual(json.loads((out / "plan.json").read_text())["mode"], "quick")
            self.assertEqual(json.loads((out / "status.json").read_text())["status"], "failed")
            with gzip.open(out / "events.jsonl.gz", "rt") as stream:
                self.assertEqual(stream.read(), "")

    def test_run_refuses_to_overwrite_existing_directory(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            sentinel = out / "keep.txt"
            sentinel.write_text("keep")
            with patch("sim.experiment.load_traces", return_value=(traces(), {})):
                with self.assertRaises(FileExistsError):
                    run_experiment(experiment(), out / "config.py", out, quick=True, workload=workload())
            self.assertEqual(sentinel.read_text(), "keep")
            self.assertFalse((out / "status.json").exists())

    def test_cli_runs_mixed_workloads_with_shared_arrivals_across_all_policies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "config.py"
            source.write_text(
                "from dataclasses import replace\n"
                "from experiment_config import CONFIG as BASE\n"
                "from sim.config import ExecutionConfig, OracleConfig\n"
                "CONFIG = replace(BASE, experiment=replace(BASE.experiment, concurrency=(2, 3), "
                "inference_splits=(90,), seeds=(0,)), "
                "oracle=OracleConfig(rollouts=1), execution=ExecutionConfig(workers=None))\n"
            )
            out = root / "run"
            completed = subprocess.run(
                [sys.executable, "-m", "sim", "run", "--config", str(source), "--out", str(out),
                 "--workload", str(ROOT / "workloads/balanced.py"), "--quick"],
                cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["cases"], 10)
            self.assertEqual(status["acceptance"], "not_evaluated")
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["schema_version"], 6)
            self.assertEqual(set(config["profiles_by_scenario"]), {"burst"})
            self.assertEqual(config["oracle"]["rollouts"], 1)
            plan = json.loads((out / "plan.json").read_text())
            self.assertEqual(plan["schema_version"], 3)
            self.assertEqual(plan["scenario"], "burst")
            self.assertEqual(plan["final_replays"], 10)
            self.assertEqual(plan["workers"], min(2, config["execution"]["workers"]))
            for name in ("runs.csv", "agents.csv", "comparisons.csv", "belady_comparisons.csv",
                         "report.md", "sources.json"):
                self.assertTrue((out / name).is_file(), name)
            with gzip.open(out / "events.jsonl.gz", "rt") as stream:
                events = [json.loads(line) for line in stream]
            self.assertEqual(sum(event["event"] == "drained" for event in events), 10)
            starts = [event for event in events if event["event"] == "case_start"]
            self.assertEqual({event["scenario"] for event in starts}, {"burst"})
            belady = [event for event in starts if event["policy"] == BELADY_ORACLE]
            self.assertEqual(len(belady), 2)
            self.assertTrue(all(event["side_limit_bytes"] is None for event in belady))
            with (out / "belady_comparisons.csv").open() as stream:
                pairs = list(csv.DictReader(stream))
            self.assertEqual([row["belady_case_id"] for row in pairs], [event["case_id"] for event in belady])
            self.assertEqual([row["shared_case_id"] for row in pairs],
                             [event["case_id"] for event in starts if event["policy"] == "shared"])
            self.assertIn("## 共享池 Belady 对照", (out / "report.md").read_text())
            workloads = json.loads((out / "workloads.json").read_text())
            self.assertTrue(all(arrival["arrival_ns"] == 0
                                for workload in workloads for arrival in workload["arrivals"]))
            with (out / "agents.csv").open() as stream:
                agents = list(csv.DictReader(stream))
            self.assertEqual(len(agents), 25)
            self.assertEqual({row["group"] for row in agents}, {"swe", "terminal"})
            for planned in workloads:
                with self.subTest(workload=planned["workload_id"]):
                    expected = [(str(a["job_id"]), a["instance"], a["group"], a["class_id"])
                                for a in planned["arrivals"]]
                    case_ids = {event["case_id"] for event in starts
                                if event["workload_id"] == planned["workload_id"]}
                    self.assertEqual(len(case_ids), 5)
                    for case_id in case_ids:
                        actual = [(r["job_id"], r["instance"], r["group"], r["class_id"])
                                  for r in agents if r["case_id"] == case_id]
                        self.assertEqual(actual, expected)
            with (out / "comparisons.csv").open() as stream:
                comparisons = list(csv.DictReader(stream))
            self.assertEqual({row["workload_fingerprint"] for row in comparisons},
                             {planned["workload_fingerprint"] for planned in workloads})
            report = (out / "report.md").read_text()
            for planned in workloads:
                self.assertIn(planned["workload_fingerprint"], report)

    def test_belady_comparisons_score_only_fully_completed_pairs(self):
        runs = []
        for seed, belady_ns in enumerate((75, 100, 125, None)):
            workload_id = f"burst/n2/seed{seed}"
            for policy, total_ns in (("shared", 100), (BELADY_ORACLE, belady_ns)):
                runs.append({
                    "workload_name": "fixture", "workload_fingerprint": "same",
                    "workload_id": workload_id, "case_id": f"{workload_id}/{policy}",
                    "scenario": "burst", "concurrency": 2, "seed": seed, "policy": policy,
                    "submitted": 2, "completed": 2 if total_ns is not None else 1,
                    "failure_reasons": "{}" if total_ns is not None else '{"kv_no_progress": 1}',
                    "total_e2e_ns": total_ns,
                })

        rows = belady_comparison_rows(runs)
        self.assertEqual([row["outcome"] for row in rows], ["win", "tie", "loss", "incomplete"])
        self.assertEqual([row["savings_ns"] for row in rows], [25, 0, -25, None])
        report = format_belady_report(rows)
        self.assertIn('| 未完成 | `{}` | `{"kv_no_progress": 1}` |', report)
