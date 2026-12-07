import csv
import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sim.config import Sources, TraceGroup, WorkloadConfig, load_workload
from sim.experiment import run_experiment
from sim.plan import build_plan
from sim.sampling import resolve_sampling
from sim.trace import Round, Trace, load_traces
from test_experiment import ROOT, experiment


def fixture():
    traces = tuple(Trace(f"t{index}", (Round(1, index + 1),)) for index in range(6))
    groups = tuple(TraceGroup(name, 1, trace_ids=(f"t{2*i}", f"t{2*i+1}"))
                   for i, name in enumerate(("swe", "terminal", "osworld")))
    workload = WorkloadConfig("mixed", Sources(Path("trace")), groups)
    provenance = {
        "trace_manifests": {trace.instance: {"model": "test", "tool_environment_id": f"env{i//2}"}
                            for i, trace in enumerate(traces)},
        "trace_class_ids": {trace.instance: f"c{i//2}" for i, trace in enumerate(traces)},
    }
    return workload, traces, provenance


class SamplingTests(unittest.TestCase):
    def test_quotas_rounding_zero_weights_and_scale_invariance(self):
        workload, traces, provenance = fixture()
        sampler = resolve_sampling(workload, traces, provenance)
        for n, expected in ((1, (1, 0, 0)), (4, (2, 1, 1)), (6, (2, 2, 2)), (8, (3, 3, 2))):
            self.assertEqual(sampler.quotas(n), expected)
        scaled = replace(workload, groups=tuple(replace(g, weight=10) for g in workload.groups))
        self.assertEqual(resolve_sampling(scaled, traces, provenance).fingerprint, sampler.fingerprint)
        zero = replace(workload, groups=tuple(replace(g, weight=(i != 0) * 1) for i, g in enumerate(workload.groups)))
        self.assertEqual(resolve_sampling(zero, traces, provenance).quotas(5), (0, 3, 2))

    def test_sampling_is_reproducible_and_replacement_is_explicit(self):
        workload, traces, provenance = fixture()
        sampler = resolve_sampling(workload, traces, provenance)
        self.assertEqual(sampler.sample(12, 0), sampler.sample(12, 0))
        self.assertNotEqual(sampler.sample(12, 0), sampler.sample(12, 1))
        arrivals, groups = sampler.sample(12, 0)
        self.assertEqual([a.job_id for a in arrivals], list(range(1, 13)))
        self.assertEqual([groups.count(g.name) for g in workload.groups], [4, 4, 4])
        self.assertLess(len({a.trace.instance for a in arrivals}), len(arrivals))
        sampler = resolve_sampling(replace(workload, replacement=False), traces, provenance)
        arrivals, _ = sampler.sample(6, 3)
        self.assertEqual(len({a.trace.instance for a in arrivals}), 6)
        with self.assertRaisesRegex(ValueError, "quota 3 exceeds pool size 2"):
            sampler.sample(7, 0)

    def test_selectors_intersect_and_invalid_pools_fail(self):
        workload, traces, provenance = fixture()
        group = TraceGroup("filtered", 1, class_ids=("c0",), trace_ids=("t0", "t1"), match={"model": "test"})
        sampler = resolve_sampling(replace(workload, groups=(group,)), traces, provenance)
        self.assertEqual([t.instance for t in sampler.pools[0]], ["t0", "t1"])
        for invalid_group, message in (
            (replace(group, trace_ids=("missing",)), "unknown trace"),
            (replace(group, class_ids=("missing",)), "unknown class"),
            (replace(group, match={"model": "missing"}), "empty candidate"),
            (replace(group, match={"bad": "test"}), "unknown match field"),
            (replace(group, weight=float("nan")), "weight"),
            (replace(group, weight=-1), "weight"),
            (replace(group, weight=True), "weight"),
            (replace(group, weight=0), "positive weight"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                resolve_sampling(replace(workload, groups=(invalid_group,)), traces, provenance)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            resolve_sampling(replace(workload, groups=(group, replace(group, name="other"))), traces, provenance)
        with self.assertRaisesRegex(ValueError, "unique names"):
            resolve_sampling(replace(workload, groups=(group, group)), traces, provenance)

    def test_quick_full_and_workers_share_sampling_and_fingerprint_tracks_data(self):
        workload, traces, provenance = fixture()
        config = replace(experiment(), concurrency=(4, 6, 8))
        quick = build_plan(config, traces, True, workload=workload, provenance=provenance)
        full = build_plan(config, traces, workload=workload, provenance=provenance)
        self.assertEqual(quick.workloads(), [w for w in full.workloads() if w["seed"] == 0])
        modified = (replace(traces[0], rounds=(Round(100, 1),)), *traces[1:])
        self.assertNotEqual(resolve_sampling(workload, modified, provenance).fingerprint, full.sampling.fingerprint)

    def test_real_workloads_and_cli_preview_from_another_directory(self):
        for path in (ROOT / "workloads").glob("*.py"):
            workload = load_workload(path)
            traces, provenance = load_traces(workload.sources)
            plan = build_plan(replace(experiment(), concurrency=(4, 6, 8)), traces,
                              workload=workload, provenance=provenance)
            self.assertTrue(all(sum(c.group_counts.values()) == c.concurrency for c in plan.cases))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "system.py"
            source.write_text("from dataclasses import replace\nfrom experiment_config import CONFIG as BASE\n"
                              "from sim.config import OracleConfig\n"
                              "CONFIG = replace(BASE, oracle=OracleConfig(bound='cp-sat'))\n")
            out = root / "preview"
            completed = subprocess.run([sys.executable, "-m", "sim", "run", "--config", str(source),
                                        "--workload", str(ROOT / "workloads/balanced.py"),
                                        "--out", str(out), "--dry-run"],
                                       cwd=root, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                       capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads((out / "status.json").read_text())["status"], "planned")
            self.assertFalse((out / "events.jsonl.gz").exists())
            self.assertFalse((out / "runs.csv").exists())
            manifest = json.loads((out / "plan.json").read_text())
            self.assertEqual(list(manifest["group_counts_by_concurrency"]["4"].values()), [2, 1, 1])
            self.assertEqual(list(manifest["group_counts_by_concurrency"]["6"].values()), [2, 2, 2])
            self.assertEqual(list(manifest["group_counts_by_concurrency"]["8"].values()), [3, 3, 2])
            sources = json.loads((out / "sources.json").read_text())
            self.assertEqual(len(sources["workload_sha256"]), 64)
        # Relative dataset paths are resolved against the workload file, independent of cwd.
        self.assertEqual(load_workload(ROOT / "workloads/balanced.py").sources.dataset, ROOT / "trace")

    def test_dry_run_never_calls_oracle_and_preserves_resolved_config(self):
        workload, traces, provenance = fixture()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "system.py"
            source.write_text("# fixture\n")
            config = replace(experiment(), concurrency=(4,))
            with patch("sim.experiment.load_traces", return_value=(traces, provenance)), \
                    patch("sim.experiment.prepare", side_effect=AssertionError("must not search")), \
                    patch("sim.experiment.require_cp_sat", side_effect=AssertionError("must not solve")):
                run_experiment(config, source, root / "preview", workload=workload, dry_run=True)
            saved = json.loads((root / "preview/config.json").read_text())
            self.assertEqual(saved["workload"]["name"], "mixed")
            self.assertNotIn("sources", saved["experiment"])

    def test_cli_requires_workload(self):
        completed = subprocess.run([sys.executable, "-m", "sim", "run", "--config", "experiment_config.py",
                                    "--out", "unused"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--workload", completed.stderr)

    def test_real_mixed_cli_reuses_arrivals_across_all_policies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "system.py"
            source.write_text(
                "from dataclasses import replace\nfrom experiment_config import CONFIG as BASE\n"
                "from sim.config import OracleConfig, ExecutionConfig\n"
                "CONFIG = replace(BASE, experiment=replace(BASE.experiment, concurrency=(3,), "
                "inference_splits=(90,), seeds=(0,)), oracle=OracleConfig(rollouts=1), "
                "execution=ExecutionConfig(workers=1))\n"
            )
            out = root / "run"
            completed = subprocess.run([sys.executable, "-m", "sim", "run", "--config", str(source),
                                        "--workload", str(ROOT / "workloads/balanced.py"),
                                        "--out", str(out), "--quick"],
                                       cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            planned = json.loads((out / "workloads.json").read_text())[0]
            expected = [(str(a["job_id"]), a["instance"], a["group"], a["class_id"])
                        for a in planned["arrivals"]]
            with (out / "agents.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            self.assertEqual({row["group"] for row in rows}, {"swe", "terminal", "osworld"})
            for case_id in {row["case_id"] for row in rows}:
                actual = [(r["job_id"], r["instance"], r["group"], r["class_id"])
                          for r in rows if r["case_id"] == case_id]
                self.assertEqual(actual, expected)
            with (out / "comparisons.csv").open() as stream:
                comparisons = list(csv.DictReader(stream))
            self.assertEqual({r["workload_fingerprint"] for r in comparisons},
                             {planned["workload_fingerprint"]})
            self.assertIn(planned["workload_fingerprint"], (out / "report.md").read_text())
