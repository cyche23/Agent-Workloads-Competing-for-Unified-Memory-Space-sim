"""Behavioral checks for prefill-first mixed batches and prefix recomputation."""

from copy import deepcopy
from dataclasses import fields, replace
from importlib.util import find_spec
import random
import unittest

from support import replay_profile, resource_timing
from sim.config import Profile, ticks
from sim.engine import Arrival, Simulator
from sim.metrics import measure_run
from sim.offline_oracle import Controller, Recipe, Schedule, forecasts
from sim.oracle_bound import lower_bound, srpt_flow_ns, workload
from sim.policies import Policy
from sim.report import total_flow_ns
from sim.trace import Round, Trace


class MixedBatchTests(unittest.TestCase):
    def run_sim(self, cfg, *arrivals):
        self.events = []
        sim = Simulator(cfg, Policy("shared"), arrivals, self.events.append, measure_memory=True)
        return self.finish_sim(sim)

    def finish_sim(self, sim):
        result = sim.run()
        run, agents = measure_run({"policy": "shared", "dynamic_budget_bytes": sim.capacity}, result)
        for job in result.jobs:
            self.assertEqual(job.outcome, "completed")
            self.assertEqual(sum(job.times.values()), job.terminal_at - job.arrival.at_ns)
        starts = self.batches()
        self.assertEqual(sum(row["duration_ns"] for row in starts),
                         result.counters.get("prefill_gpu_ns", 0) + result.counters.get("decode_gpu_ns", 0))
        for row in starts:
            self.assertLessEqual(len(row["job_ids"]), sim.profile.max_batch)
            self.assertEqual(len(row["job_ids"]), len(set(row["job_ids"])))
            self.assertLessEqual(sum(n for n, kind in zip(row["tokens"], row["member_kinds"])
                                     if kind == "prefill"), sim.profile.prefill_chunk_tokens)
        self.assertFalse(any("reprefill" in name for name in run if name != "reprefill_tokens"))
        self.assertTrue(all("reprefill_s" not in agent for agent in agents))
        self.assertGreaterEqual(run["mean_active_utilization"], run["mean_productive_utilization"])
        return result

    def batches(self):
        return [row for row in self.events if row["event"] == "batch_start"]

    def test_resource_timing_is_required_and_rates_are_removed(self):
        self.assertNotIn("prefill_tps", {field.name for field in fields(Profile)})
        self.assertNotIn("decode_tps", {field.name for field in fields(Profile)})
        with self.assertRaisesRegex(ValueError, "resource_timing must be a ResourceTiming"):
            replace(replay_profile(), resource_timing=None).validate()

    def test_mixed_step_uses_only_prefill_timing_and_counts_gpu_once(self):
        cfg = replay_profile()
        prefill = Arrival(1, Trace("prefill", (Round(2, 1),)))
        decode = Arrival(2, Trace("decode", (Round(0, 2),)))
        alone = self.run_sim(cfg, prefill)
        prefill_duration = self.batches()[0]["duration_ns"]
        result = self.run_sim(cfg, prefill, decode)
        mixed, pure = self.batches()
        self.assertEqual(mixed["batch"], "mixed")
        self.assertEqual(mixed["member_kinds"], ["prefill", "decode"])
        self.assertEqual(mixed["tokens"], [2, 1])
        self.assertEqual(mixed["duration_ns"], prefill_duration)
        self.assertEqual(mixed["duration_ns"], ticks(0.2))
        self.assertEqual(pure["steps"], 1)
        self.assertEqual(result.jobs[0].terminal_at, alone.jobs[0].terminal_at)
        self.assertEqual(result.jobs[1].terminal_at, ticks(0.3))
        self.assertEqual(result.counters["mixed_batches"], 1)
        self.assertEqual(result.counters["prefill_batches"], 1)
        self.assertEqual(result.counters["decode_batches"], 2)
        self.assertEqual(result.counters["max_prefill_batch"], 1)
        self.assertEqual(result.counters["max_decode_batch"], 1)
        self.assertEqual(result.jobs[0].counts["first_tokens_from_prefill"], 1)
        self.assertEqual(result.jobs[1].counts["first_tokens_from_prefill"], 0)

    def test_prefill_owns_full_batch_before_decode(self):
        result = self.run_sim(replay_profile(max_batch=2),
                              Arrival(1, Trace("a", (Round(1, 0),))),
                              Arrival(2, Trace("b", (Round(1, 0),))),
                              Arrival(3, Trace("decode", (Round(0, 1),))))
        self.assertEqual([row["job_ids"] for row in self.batches()], [[1, 2], [3]])
        self.assertEqual(result.jobs[2].times["gpu_wait"], ticks(0.2))
        self.assertEqual(result.counters.get("mixed_batches", 0), 0)

    def test_exhausted_prefill_budget_leaves_decode_slots_and_preserves_fifo(self):
        self.run_sim(replay_profile(prefill_chunk_tokens=2),
                     Arrival(1, Trace("a", (Round(3, 0),))),
                     Arrival(2, Trace("b", (Round(1, 0),))),
                     Arrival(3, Trace("decode", (Round(0, 2),))))
        self.assertEqual([row["job_ids"] for row in self.batches()], [[1, 3], [2, 1, 3]])
        self.assertEqual([row["tokens"] for row in self.batches()], [[2, 1], [1, 1, 1]])
        self.assertTrue(all(row["steps"] == 1 for row in self.batches()))

    def test_arrivals_join_at_next_boundary_and_partial_prefill_goes_to_tail(self):
        result = self.run_sim(replay_profile(),
                              Arrival(1, Trace("a", (Round(8, 1),))),
                              Arrival(2, Trace("b", (Round(1, 1),)), ticks(0.1)),
                              Arrival(3, Trace("decode", (Round(0, 2),)), ticks(0.2)))
        self.assertEqual([row["job_ids"] for row in self.batches()], [[1], [2, 1, 3], [1, 3]])
        self.assertEqual(self.batches()[1]["at_ns"], ticks(0.4))
        self.assertEqual([job.counts["first_tokens_from_prefill"] for job in result.jobs], [1, 1, 0])
        self.assertEqual(result.jobs[2].terminal_at, ticks(0.9))

    def test_single_slot_and_empty_requests(self):
        result = self.run_sim(replay_profile(max_batch=1),
                              Arrival(1, Trace("prefill", (Round(1, 1),))),
                              Arrival(2, Trace("decode", (Round(0, 3),))),
                              Arrival(3, Trace("empty", (Round(0, 0),))))
        self.assertEqual([row["batch"] for row in self.batches()], ["prefill", "decode"])
        self.assertEqual(self.batches()[1]["steps"], 3)
        self.assertEqual(result.jobs[2].terminal_at, 0)

    def test_cutoff_resume_and_snapshot_preserve_an_inflight_mixed_batch(self):
        args = (replay_profile(prefill_chunk_tokens=1), Policy("shared"),
                (Arrival(1, Trace("prefill", (Round(3, 2),))),
                 Arrival(2, Trace("decode", (Round(0, 4),)))))
        full = Simulator(*args, measure_memory=True).run()
        sim = Simulator(*args, measure_memory=True)
        self.assertFalse(sim.replay(until=ticks(0.05)))
        self.assertEqual([member.kind for member in sim.gpu_members], ["prefill", "decode"])
        snapshot = deepcopy(sim)
        self.assertEqual(sim.run(), full)
        self.assertEqual(snapshot.run(), full)

    def warm_sim(self, cfg, rounds, retained):
        """Resume completed first rounds with idle or evicted private prefixes."""
        arrivals = tuple(Arrival(i + 1, Trace(str(i), (Round(4, 0), round_)))
                         for i, round_ in enumerate(rounds))
        self.events = []
        sim = Simulator(cfg, Policy("shared"), arrivals, self.events.append, measure_memory=True)
        sim.events.clear()
        for job, resident in zip(sim.jobs, retained):
            job.turn = 1
            job.counts["prefill_tokens"] = 4
            job.counts["rounds_executed"] = 1
            state = "idle" if resident else "evicted"
            sim.set_slot(job, "kv", state, resident)
        return sim

    def test_multiple_restorations_new_prefill_and_decode_share_one_batch(self):
        cfg = replay_profile(max_batch=4, prefill_chunk_tokens=9)
        sim = self.warm_sim(cfg, (Round(5, 1, prefix=4), Round(5, 1, prefix=4),
                                  Round(1, 1), Round(0, 2)), (0, 2, 0, 0))
        for job in sim.jobs:
            slot = job.slots["kv"]
            sim.start_inference(job, sim.timing.peak_kv_bytes(job.round), slot.state, slot.resident)
        result = self.finish_sim(sim)
        first = self.batches()[0]
        self.assertEqual(first["job_ids"], [1, 2, 3, 4])
        self.assertEqual(first["restore_tokens"], [4, 2, 0, 0])
        self.assertEqual(first["new_tokens"], [1, 1, 1, 0])
        self.assertEqual(first["first_output_tokens"], 3)
        self.assertEqual(first["duration_ns"], ticks(0.9))
        self.assertEqual([job.counts["reprefill_tokens"] for job in result.jobs], [4, 2, 0, 0])
        self.assertEqual([job.counts["first_tokens_from_prefill"] for job in result.jobs], [1, 1, 1, 0])

    def test_decode_advances_between_restore_chunks_and_productive_excludes_pure_restore(self):
        sim = self.warm_sim(replay_profile(prefill_chunk_tokens=1),
                            (Round(4, 0, prefix=4), Round(0, 3)), (2, 0))
        for job in sim.jobs:
            slot = job.slots["kv"]
            sim.start_inference(job, sim.timing.peak_kv_bytes(job.round), slot.state, slot.resident)
        result = self.finish_sim(sim)
        self.assertEqual([row["batch"] for row in self.batches()], ["mixed", "mixed", "decode"])
        self.assertEqual([row["context_tokens"] for row in self.batches()], [[2, 1], [3, 2], [3]])
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 2)
        self.assertEqual(result.jobs[1].counts["decode_tokens"], 3)
        self.assertEqual(result.counters["active_byte_ns"], ticks(0.8))
        self.assertEqual(result.counters["productive_byte_ns"], ticks(0.3))

    def test_oracle_estimate_combines_restore_and_new_prompt_chunks(self):
        resource = replace(resource_timing(weight_s=0.1), prefill_overhead_s=0.2)
        cfg = replay_profile(resource_timing=resource)
        sim = self.warm_sim(cfg, (Round(5, 1, prefix=4, tool_ns=ticks(1)),), (1,))
        job = sim.jobs[0]
        sim.start_inference(job, sim.timing.peak_kv_bytes(job.round), "idle", 1)
        controller = Controller(sim, Schedule(Recipe(1)), forecasts(cfg, (job.arrival,)), collect=False)
        turn, eta = controller.future_use(job, "tool")
        self.assertEqual(turn, 1)
        self.assertEqual(eta, ticks(0.6))

    def test_mixed_decode_lower_bound_does_not_add_overlapping_work(self):
        resource = resource_timing(weight_s=0.1)
        slow = replace(resource.decode_bands[0], weight_bytes_per_s=1)
        resource = replace(resource, decode_bands=(resource.decode_bands[0], slow, slow))
        cfg = replay_profile(max_batch=4, prefill_chunk_tokens=1, resource_timing=resource)
        arrivals = (Arrival(1, Trace("prefill", (Round(2, 0),))),
                    *(Arrival(i, Trace(str(i), (Round(0, 2),))) for i in (2, 3, 4)))
        flow = total_flow_ns(self.run_sim(cfg, *arrivals))
        self.assertEqual(flow, ticks(0.8))
        # The former additive single-server relaxation exceeds this feasible replay.
        self.assertGreater(srpt_flow_ns([(0, ticks(0.2))] + [(0, ticks(0.1))] * 3), flow)
        bound = lower_bound(cfg, arrivals, flow)
        self.assertLessEqual(bound.lower_ns, flow)
        work = workload(cfg, arrivals)
        self.assertLess(work[1][0].decode_work_ns, ticks(0.1))
        if find_spec("ortools") is not None:
            cp_bound = lower_bound(cfg, arrivals, flow, method="cp-sat", solve_s=2)
            self.assertLessEqual(cp_bound.lower_ns, flow)
            self.assertGreaterEqual(cp_bound.lower_ns, bound.lower_ns)

    def test_bounds_and_conservation_across_shapes(self):
        rng = random.Random(70)
        for max_batch in (1, 2, 4):
            for chunk in (1, 4):
                with self.subTest(max_batch=max_batch, chunk=chunk):
                    arrivals = tuple(Arrival(i, Trace(str(i), (
                        Round(rng.randrange(6), rng.randrange(5), tool_ns=ticks(0.05)),
                        Round(4, rng.randrange(5), prefix=1),
                    )), ticks(i * 0.02)) for i in range(1, 5))
                    cfg = replay_profile(max_batch=max_batch, prefill_chunk_tokens=chunk)
                    flow = total_flow_ns(self.run_sim(cfg, *arrivals))
                    self.assertLessEqual(lower_bound(cfg, arrivals, flow).lower_ns, flow)
