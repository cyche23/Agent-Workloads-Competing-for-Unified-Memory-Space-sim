import itertools
import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from support import resource_timing

from sim.config import ExecutionConfig, Experiment, GIB, OracleConfig, Profile, RunConfig, Sources, TraceGroup, WorkloadConfig, ticks
from sim.engine import Arrival, Policy, Simulator
from sim.experiment import execute
from sim.offline_experiment import acceptance, comparison_rows, prepare
from sim.offline_oracle import completion_signature, forecasts, replay_selected, rollout, search_variant, total_flow_ns
from sim.oracle_bound import lower_bound
from sim.plan import build_plan
from sim.policies import BELADY_ORACLE, OFFLINE_ORACLE
from sim.results import ResultWriter
from sim.trace import Round, Trace


def profile(capacity, **overrides):
    values = dict(
        dram_gib=capacity / GIB, static_gib=0, kv_bytes_per_token=1,
        resource_timing=resource_timing(dense_s_per_token=1), max_batch=1, prefill_chunk_tokens=64,
        kv_evict_s=0, tool_save_s=0, tool_write_s=0, tool_release_s=0,
        tool_read_s=0, tool_restore_s=0, tool_restore_peak_mib=0, prefix_fraction=1,
    )
    return Profile(**(values | overrides))


class OfflineOracleTests(unittest.TestCase):
    def test_initial_oracle_schedule_replays_shared_admission(self):
        arrivals = tuple(Arrival(job_id, Trace(str(job_id), (Round(0, 1),))) for job_id in (4, 2, 1, 3))
        device = profile(4)
        shared = Simulator(device, Policy("shared"), arrivals).run()
        logged = []
        candidate = search_variant(device, arrivals, Policy(OFFLINE_ORACLE), budget=1, log=logged.append)
        admits = [(row["job_id"], row["at_ns"]) for row in logged if row["event"] == "program_admit"]
        self.assertEqual(admits, [(job_id, 0) for job_id in (1, 2, 3, 4)])
        self.assertEqual(completion_signature(candidate.result), completion_signature(shared))

    def test_oracle_search_and_replay_support_overlapping_reclaims(self):
        idle_tool = Trace("idle_tool", (Round(0, 0, tool_ns=ticks(0.1)), Round(0, 20)), 4, 4)
        idle_kv = Trace("idle_kv", (Round(4, 0, tool_ns=ticks(10)), Round(4, 0, prefix=4)), 1, 1)
        newcomer = Trace("newcomer", (Round(4, 0),))
        arrivals = (Arrival(1, idle_tool), Arrival(2, idle_kv),
                    Arrival(3, newcomer, ticks(1)), Arrival(4, newcomer, ticks(1.05)))
        device = profile(30, resource_timing=resource_timing(), kv_evict_s=0.2, tool_save_s=0.25,
                         tool_write_s=0.3, tool_release_s=0.2)
        policy = Policy(OFFLINE_ORACLE)
        shared = Simulator(device, Policy("shared"), arrivals).run()
        events = []
        initial = search_variant(device, arrivals, policy, budget=1, log=events.append)
        self.assertEqual(completion_signature(initial.result), completion_signature(shared))
        starts = [row for row in events if row["event"] == "reclaim_start"]
        self.assertEqual([(row["job_id"], row["at_ns"]) for row in starts],
                         [(3, ticks(1)), (4, ticks(1.05))])
        admits = [row for row in events if row["event"] == "admit" and row["job_id"] in (3, 4)]
        self.assertEqual([(row["job_id"], row["at_ns"]) for row in admits],
                         [(4, ticks(1.25)), (3, ticks(1.75))])
        self.assertTrue(all(not row.get("oracle_bypass", False) for row in admits))

        candidate, _ = search_variant(device, arrivals, policy, budget=32, replay=False)
        first_events, second_events = [], []
        first = replay_selected(Simulator(device, policy, arrivals, first_events.append), candidate)
        second = replay_selected(Simulator(device, policy, arrivals, second_events.append), candidate)
        self.assertEqual(completion_signature(first), candidate.signature)
        self.assertEqual(first, second)
        self.assertEqual(first_events, second_events)
        self.assertTrue(all(job.outcome == "completed" for job in first.jobs))
        self.assertLessEqual(total_flow_ns(first), total_flow_ns(shared))

    def test_offline_comparisons_select_fixed_split_and_track_incomplete_baselines(self):
        traces = (Trace("short", (Round(0, 1),)), Trace("long", (Round(2, 2),)))
        config = Experiment(
            profile(4), concurrency=(2,), inference_splits=(50, 75), seeds=(0,),
        )
        workload = WorkloadConfig("fixture", Sources(Path("trace")), (TraceGroup("all", 1),), replacement=False)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            plan = build_plan(RunConfig(config, execution=ExecutionConfig(workers=1)), traces, workload=workload)
            runs, _ = execute(plan, ResultWriter(out))
            schedules = json.loads((out / "oracle_schedules.json").read_text(encoding="utf-8"))
            tight_out = out / "tight"
            tight_out.mkdir()
            tight_plan = build_plan(RunConfig(replace(config, profile=profile(3)),
                                             execution=ExecutionConfig(workers=1)), traces, workload=workload)
            tight_runs, _ = execute(tight_plan, ResultWriter(tight_out))
        self.assertEqual({row["policy"] for row in runs}, {
            "fixed", "shared", BELADY_ORACLE, OFFLINE_ORACLE, "relaxed",
        })
        self.assertEqual(len(schedules), 1)
        self.assertTrue(schedules[0]["case_id"].endswith("/oracle_offline_no_prefetch"))
        self.assertEqual({schedule["case_id"] for schedule in schedules}, {
            row["case_id"] for row in runs if row["oracle_rollouts"] > 0
        })
        rows = comparison_rows(runs)
        self.assertEqual(len(rows), 2)
        self.assertFalse(any("prefetch" in key for row in rows for key in row))
        other = [{**row, "workload_name": "other", "workload_fingerprint": "other"} for row in runs]
        for row in other:
            if row["policy"] == "fixed":
                row["completed"] = 2
                row["goodput_per_min"] = 1000 if row["inference_percent"] == 50 else 0
        combined = comparison_rows(runs + other)
        self.assertEqual(len(combined), 4)
        self.assertEqual({row["workload_fingerprint"]: row["baseline_inference_percent"]
                          for row in combined if row["baseline_policy"] == "fixed"},
                         {runs[0]["workload_fingerprint"]: 75, "other": 50})
        burst = {row["baseline_policy"]: row for row in rows if row["scenario"] == "burst"}
        self.assertEqual(burst["fixed"]["baseline_inference_percent"], 75)
        self.assertEqual(burst["fixed"]["baseline_completed"], 2)
        self.assertEqual(burst["shared"]["outcome"], "win")
        self.assertEqual(burst["shared"]["bound_status"], "analytic")
        self.assertGreater(burst["shared"]["baseline_active_utilization"], 0)
        tight = {row["baseline_policy"]: row for row in comparison_rows(tight_runs)}
        self.assertEqual(tight["fixed"]["outcome"], "incomplete")
        self.assertIsNone(tight["fixed"]["realized_savings_ns"])
        self.assertEqual(tight["shared"]["baseline_completed"], 2)
        shared = [row for row in rows if row["baseline_policy"] == "shared"]
        self.assertEqual(acceptance(shared, evaluate=True)["primary_workloads"], 1)
        subset = comparison_rows([row for row in runs if row["policy"] != "fixed"])
        self.assertEqual(subset, shared)

    def test_oracle_replays_partial_eviction_of_its_chosen_victim(self):
        oldest = Trace("oldest", (Round(6, 0, tool_ns=ticks(30)), Round(6, 0, prefix=6)))
        alternative = Trace("alternative", (Round(8, 0, tool_ns=ticks(30)), Round(8, 0)))
        newcomer = Trace("newcomer", (Round(4, 0),))
        arrivals = (Arrival(1, oldest), Arrival(2, alternative), Arrival(3, newcomer, ticks(15)))
        device = profile(16)
        policy = Policy(OFFLINE_ORACLE)
        candidate, _ = search_variant(device, arrivals, policy, budget=1, replay=False)
        schedule = next(
            neighbor for neighbor in candidate.neighbors
            if neighbor.edits[-1].action.kind == "reclaim"
            and neighbor.edits[-1].action.victims == ((2, "kv"),)
        )
        events = []
        result, controller = rollout(
            device, arrivals, policy, forecasts(device, arrivals), schedule, collect=False, log=events.append,
        )
        self.assertEqual(controller.applied, 1)
        finish, = [row for row in events if row["event"] == "evict_finish"]
        self.assertEqual((finish["job_id"], finish["released_bytes"], finish["kv_resident_bytes"]), (2, 2, 12))
        self.assertLessEqual(result.peaks["charged_bytes"], device.capacity)
        self.assertTrue(all(job.outcome == "completed" for job in result.jobs))

        sim = Simulator(device, policy, arrivals)
        with self.assertRaisesRegex(ValueError, "explicit admission controller"):
            sim.run()
        direct = replay_selected(sim, candidate)
        self.assertIs(direct.jobs[0], sim.jobs[0])
        self.assertEqual(completion_signature(direct), candidate.signature)

    def test_impossible_workload_has_no_complete_flow(self):
        arrivals = tuple(Arrival(job_id, Trace(str(job_id), (Round(2, 0),))) for job_id in range(1, 6))
        results = prepare(profile(1), arrivals, OracleConfig(rollouts=16, bound="analytic"))
        self.assertEqual(results.oracle.completed, 0)
        self.assertIsNone(results.oracle.flow)
        self.assertTrue(all(outcome == "kv_allocation_exceeds_cap" for _, _, outcome in results.oracle.signature))

    def test_small_optimum_matches_exhaustive_program_order(self):
        arrivals = tuple(Arrival(i, Trace(str(i), (Round(0, i),))) for i in (4, 1, 2))
        device = profile(4)
        exact = []
        for order in itertools.permutations(arrivals):
            sim = Simulator(device, Policy(OFFLINE_ORACLE), arrivals)

            def admit():
                if not sim.active_programs and sim.program_queue:
                    next_job = next(job for arrival in order for job in sim.program_queue if job.id == arrival.job_id)
                    sim.start_program(next_job)
                sim.admit_requests()

            exact.append(total_flow_ns(sim.run(admission=admit)))
        minimum = min(exact)
        method = "cp-sat" if find_spec("ortools") else "analytic"
        bound = lower_bound(device, arrivals, minimum, method=method, solve_s=2)
        full = search_variant(device, arrivals, Policy(OFFLINE_ORACLE), budget=32).result
        self.assertEqual(minimum, ticks(11))
        self.assertEqual(bound.lower_ns, minimum)
        self.assertLessEqual(minimum, total_flow_ns(full))

    @unittest.skipUnless(find_spec("ortools"), "requires the optional CP-SAT dependency")
    def test_memory_relaxation_strengthens_bound(self):
        arrivals = tuple(Arrival(i, Trace(str(i), (Round(1, 0, tool_ns=ticks(2)),), tool_peak=5))
                         for i in (1, 2))
        device = profile(5, kv_bytes_per_token=5)
        result = search_variant(device, arrivals, Policy(OFFLINE_ORACLE), budget=16).result
        upper = total_flow_ns(result)
        self.assertEqual(upper, ticks(9))
        bound = lower_bound(device, arrivals, upper, method="cp-sat", solve_s=2)
        self.assertLess(bound.analytic_ns, bound.lower_ns)
        self.assertGreaterEqual(bound.lower_ns, ticks(8.7))
        self.assertLessEqual(bound.lower_ns, upper)
