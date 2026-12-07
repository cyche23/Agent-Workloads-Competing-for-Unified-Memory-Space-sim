import itertools
import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.config import ExecutionConfig, Experiment, GIB, OracleConfig, Profile, RunConfig, Sources, TraceGroup, WorkloadConfig, ticks
from sim.engine import Arrival, Policy, Simulator
from sim.experiment import execute
from sim.offline_experiment import acceptance, comparison_rows, prepare
from sim.offline_oracle import completion_signature, replay_selected, search_variant, total_flow_ns
from sim.oracle_bound import lower_bound
from sim.plan import build_plan
from sim.results import ResultWriter
from sim.trace import Round, Trace


def profile(capacity, **overrides):
    values = dict(
        dram_gib=capacity / GIB, static_gib=0, kv_bytes_per_token=1,
        prefill_tps=(1,), decode_tps=(1,), max_batch=1, prefill_chunk_tokens=64,
        kv_evict_s=0, tool_save_s=0, tool_write_s=0, tool_release_s=0,
        tool_read_s=0, tool_restore_s=0, tool_restore_peak_mib=0, prefix_fraction=1,
    )
    return Profile(**(values | overrides))


class OfflineOracleTests(unittest.TestCase):
    def test_initial_oracle_schedule_replays_shared_admission(self):
        arrivals = tuple(Arrival(job_id, Trace(str(job_id), (Round(0, 1),))) for job_id in (4, 2, 1, 3))
        device = profile(4)
        shared = Simulator(device, Policy("shared"), arrivals).run()
        for policy in ("oracle_offline_no_prefetch", "oracle_offline"):
            logged = []
            candidate = search_variant(device, arrivals, Policy(policy), budget=1, log=logged.append)
            admits = [(row["job_id"], row["at_ns"]) for row in logged if row["event"] == "program_admit"]
            self.assertEqual(admits, [(job_id, 0) for job_id in (1, 2, 3, 4)])
            self.assertEqual(completion_signature(candidate.result), completion_signature(shared))

    def test_offline_comparisons_select_fixed_split_and_track_incomplete_baselines(self):
        traces = (Trace("short", (Round(0, 1),)), Trace("long", (Round(2, 1),)))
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
            "fixed", "shared", "oracle_offline_no_prefetch", "oracle_offline", "relaxed",
        })
        self.assertEqual({schedule["case_id"] for schedule in schedules}, {
            row["case_id"] for row in runs if row["oracle_rollouts"] > 0
        })
        rows = comparison_rows(runs)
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

    def test_search_prefetches_reusable_kv_during_tool_window(self):
        trace = Trace("kv", (Round(9, 1, tool_ns=ticks(3)), Round(9, 1, prefix=9)), tool_peak=4)
        device = profile(13, prefill_tps=(10,))
        arrivals = (Arrival(1, trace),)
        baseline = Simulator(device, Policy("shared"), arrivals).run()
        events = []
        oracle = search_variant(device, arrivals, Policy("oracle_offline"), budget=32, log=events.append).result
        self.assertEqual(total_flow_ns(baseline) - total_flow_ns(oracle), ticks(0.9))
        self.assertEqual(oracle.counters["kv_prefetch_hits"], 1)
        self.assertEqual(oracle.counters["kv_prefetch_tokens"], 9)
        self.assertEqual(oracle.jobs[0].counts["reprefill_tokens"], 0)
        self.assertEqual(oracle.jobs[0].counts["reused_prompt_tokens"], 9)
        self.assertLessEqual(oracle.peaks["charged_bytes"], device.capacity)
        started = next(row for row in events if row["event"] == "prefetch_start")
        self.assertEqual(started["kv_reserved_bytes"], 9)
        self.assertEqual(started["tool_resident_bytes"], 4)
        sim = Simulator(device, Policy("oracle_offline"), arrivals)
        with self.assertRaisesRegex(ValueError, "explicit admission controller"):
            sim.run()
        candidate, _ = search_variant(device, arrivals, sim.policy, budget=32, replay=False)
        direct = replay_selected(sim, candidate)
        self.assertIs(direct.jobs[0], sim.jobs[0])
        self.assertEqual(completion_signature(direct), completion_signature(oracle))

    def test_tool_waits_for_inflight_prefetch_on_shared_disk(self):
        trace = Trace("tool", (Round(0, 1, tool_ns=ticks(1)), Round(0, 1, tool_ns=ticks(1))),
                      tool_resident=2, tool_peak=4)
        device = profile(8, tool_read_s=2, tool_write_s=0.2, tool_restore_s=0.4)
        events = []
        sim = Simulator(device, Policy("oracle_offline"), (Arrival(1, trace),), events.append)
        job = sim.jobs[0]
        prefetched = False

        def admit():
            nonlocal prefetched
            sim.admit()
            slot = job.slots["tool"]
            if job.turn == 1 and job.phase == "gpu_wait" and slot.state == "idle":
                sim.start_eviction(job, "tool")
            if job.turn == 1 and job.phase == "decode" and slot.state == "evicted" and not prefetched:
                sim.prefetch_tool(job, job.turn)
                prefetched = True

        result = sim.run(admission=admit)
        self.assertEqual(result.jobs[0].outcome, "completed")
        self.assertEqual(result.counters["tool_prefetch_hits"], 1)
        self.assertEqual(job.counts["tool_restores"], 0)
        io = [(row["direction"], row["start_ns"], row["end_ns"])
              for row in events if row["event"] == "checkpoint_io_enqueue"]
        self.assertEqual(len(io), 2)
        self.assertEqual((io[0][0], io[1][0]), ("write", "read"))
        self.assertLessEqual(io[0][2], io[1][1])
        second_tool = next(row for row in events if row["event"] == "tool_start" and row["turn"] == 2)
        prefetch_finish = next(row for row in events if row["event"] == "prefetch_finish")
        self.assertEqual(second_tool["at_ns"], prefetch_finish["at_ns"])
        self.assertTrue(any(row.get("reason") == "own_prefetch" for row in events))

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
            sim = Simulator(device, Policy("oracle_offline_no_prefetch"), arrivals)

            def admit():
                if not sim.active_programs and sim.program_queue:
                    next_job = next(job for arrival in order for job in sim.program_queue if job.id == arrival.job_id)
                    sim.start_program(next_job)
                sim.admit_requests()

            exact.append(total_flow_ns(sim.run(admission=admit)))
        minimum = min(exact)
        method = "cp-sat" if find_spec("ortools") else "analytic"
        bound = lower_bound(device, arrivals, minimum, method=method, solve_s=2)
        full = search_variant(device, arrivals, Policy("oracle_offline"), budget=32).result
        self.assertEqual(minimum, ticks(11))
        self.assertEqual(bound.lower_ns, minimum)
        self.assertLessEqual(minimum, total_flow_ns(full))

    @unittest.skipUnless(find_spec("ortools"), "requires the optional CP-SAT dependency")
    def test_memory_relaxation_strengthens_bound(self):
        arrivals = tuple(Arrival(i, Trace(str(i), (Round(1, 0, tool_ns=ticks(2)),), tool_peak=5))
                         for i in (1, 2))
        device = profile(5, kv_bytes_per_token=5)
        result = search_variant(device, arrivals, Policy("oracle_offline"), budget=16).result
        upper = total_flow_ns(result)
        self.assertEqual(upper, ticks(9))
        bound = lower_bound(device, arrivals, upper, method="cp-sat", solve_s=2)
        self.assertLess(bound.analytic_ns, bound.lower_ns)
        self.assertGreaterEqual(bound.lower_ns, ticks(8.7))
        self.assertLessEqual(bound.lower_ns, upper)
