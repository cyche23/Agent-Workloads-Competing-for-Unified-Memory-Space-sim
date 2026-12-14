"""Resource timing, inference scheduling, prefix recovery, and replay bounds."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import random
import unittest

from experiment_config import CONFIG
from support import replay_profile, resource_timing
from sim.config import GIB, ticks
from sim.engine import Arrival, Simulator
from sim.metrics import measure_run
from sim.offline_oracle import Controller, Recipe, Schedule, forecasts
from sim.oracle_bound import lower_bound, srpt_flow_ns, workload
from sim.policies import Policy
from sim.report import total_flow_ns
from sim.timing import Timing
from sim.trace import Round, Trace


REFERENCE = CONFIG.experiment.profile


def small_profile(*, chunk=4, capacity=32):
    return replace(REFERENCE, prefill_chunk_tokens=chunk, max_batch=3, static_gib=0,
                   dram_gib=capacity * REFERENCE.kv_bytes_per_token / GIB)


class ResourceTimingTests(unittest.TestCase):
    def test_prefill_tile_cost_and_aggregate_inputs(self):
        timing = Timing(REFERENCE)
        costs = [timing.prefill_ns(((8192, n),)) - timing.prefill_ns(((0, n),)) for n in (16, 64, 128, 256)]
        self.assertLessEqual(max(costs[:3]) - min(costs[:3]), 1)
        self.assertGreater(costs[3], costs[2])
        estimate = timing.prefill_from_totals(2, 128, 16512, finishing=2)
        self.assertEqual(estimate.duration_ns, timing.prefill_ns(((8192, 64), (8192, 64)), 2))
        self.assertTrue(estimate.approximate_shape)
        self.assertFalse(estimate.extrapolated)
        with self.assertRaises(ValueError):
            timing.prefill_from_totals(2, 1, 16)

    def test_compute_bandwidth_and_model_config(self):
        ref = Timing(REFERENCE)
        config = REFERENCE.resource_timing
        faster_compute = Timing(replace(REFERENCE, resource_timing=replace(config, compute_scale=2)))
        slower_bandwidth = Timing(replace(REFERENCE, resource_timing=replace(config, bandwidth_scale=0.5)))
        heavier = replace(config.geometry, weight_bytes=2 * config.geometry.weight_bytes)
        heavier_model = Timing(replace(REFERENCE, resource_timing=replace(config, model=heavier)))
        self.assertLess(faster_compute.prefill_ns(((0, 2048),)), ref.prefill_ns(((0, 2048),)))
        self.assertEqual(faster_compute.decode_span_ns(1, 512), ref.decode_span_ns(1, 512))
        self.assertGreater(slower_bandwidth.decode_span_ns(4, 64000), ref.decode_span_ns(4, 64000))
        self.assertGreater(heavier_model.prefill_ns(((0, 16),)), ref.prefill_ns(((0, 16),)))
        self.assertTrue(faster_compute.prefill_extrapolated(((1024, 64),)))

    def test_decode_grouping_and_extrapolation_match_individual_steps(self):
        batch, steps = 3, 125
        resource = REFERENCE.resource_timing
        for knee in (0, 22016):
            with self.subTest(knee=knee):
                band = replace(resource.decode_bands[0], kv_knee_bytes=knee * REFERENCE.kv_bytes_per_token)
                timing = Timing(replace(REFERENCE, resource_timing=replace(resource, decode_bands=(band,))))
                start = max(batch, knee - 35)
                cumulative = [0]
                for i in range(steps):
                    cumulative.append(cumulative[-1] + timing.decode_span_ns(batch, start + i * batch))
                for i, elapsed in enumerate(cumulative[1:], 1):
                    self.assertEqual(timing.decode_span_ns(batch, start, i), elapsed)
                    self.assertEqual(timing.decode_steps_before(batch, start, steps, elapsed), i)
                    self.assertEqual(timing.decode_steps_before(batch, start, steps, elapsed - 1), max(1, i - 1))
        timing = Timing(REFERENCE)
        contexts = (40959, 40960)
        total = timing.decode_span_ns(2, sum(contexts), 4)
        self.assertEqual(timing.decode_extrapolated(contexts, 4, total),
                         (3, total - timing.decode_span_ns(2, sum(contexts))))

    def test_unified_decode_without_batch_cliffs(self):
        timing = Timing(REFERENCE)
        self.assertEqual(len(REFERENCE.resource_timing.decode_bands), 1)
        for context in (24576, 49152, 105472):
            durations = [timing.decode_span_ns(batch, context) for batch in range(1, 9)]
            self.assertEqual(len(set(durations)), 1)
        for per_request in (8192, 32000, 40960):
            throughput = [batch / timing.decode_span_ns(batch, batch * per_request)
                          for batch in range(1, 9)]
            self.assertTrue(all(b > a for a, b in zip(throughput, throughput[1:])))

    def test_decode_band_validation_and_legacy_configuration(self):
        resource = resource_timing()
        band = resource.decode_bands[0]
        for count in (0, 2, 4):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "one shared decode band"):
                replace(resource, decode_bands=(band,) * count).validate()
        legacy = replace(resource, decode_bands=(band, replace(band, weight_bytes_per_s=5),
                                                replace(band, weight_bytes_per_s=2)))
        legacy.validate()
        timing = Timing(replay_profile(resource_timing=legacy))
        self.assertEqual([timing.decode_span_ns(batch, 100) for batch in (1, 2, 3, 5, 6, 8)],
                         [ticks(s) for s in (1, 1, 2, 2, 5, 5)])

    def test_resource_timing_is_required(self):
        with self.assertRaisesRegex(ValueError, "resource_timing must be a ResourceTiming"):
            replace(replay_profile(), resource_timing=None).validate()


class ReplayAssertions:
    """Shared replay invariants without inheriting discoverable test methods."""

    def run_sim(self, cfg, *arrivals):
        self.events = []
        sim = Simulator(cfg, Policy("shared"), arrivals, self.events.append, measure_memory=True)
        return self.finish_sim(sim)

    def finish_sim(self, sim):
        result = sim.run()
        run, _ = measure_run({"policy": "shared", "dynamic_budget_bytes": sim.capacity}, result)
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
        self.assertGreaterEqual(run["mean_active_utilization"], run["mean_productive_utilization"])
        return result

    def batches(self):
        return [row for row in self.events if row["event"] == "batch_start"]


class InferenceReplayTests(ReplayAssertions, unittest.TestCase):
    def test_global_chunk_budget_first_output_and_zero_prompt(self):
        a = Arrival(1, Trace("a", (Round(6, 3),)))
        b = Arrival(2, Trace("b", (Round(2, 1),)))
        result = self.run_sim(small_profile(), a, b)
        batches = [e for e in self.events if e["event"] == "batch_start"]
        self.assertEqual([e["tokens"] for e in batches[:2]], [[4], [2, 2]])
        self.assertEqual(batches[1]["context_tokens"], [0, 4])
        self.assertEqual([e["first_output_tokens"] for e in batches[:2]], [0, 2])
        self.assertEqual(batches[2]["context_tokens"], [7])
        self.assertEqual(batches[2]["steps"], 2)
        self.assertEqual([job.counts["decode_tokens"] for job in result.jobs], [3, 1])
        targets = [e["target_bytes"] // REFERENCE.kv_bytes_per_token for e in self.events if e["event"] == "admit"]
        self.assertEqual(targets, [8, 2])
        empty = self.run_sim(small_profile(), Arrival(1, Trace("empty", (Round(0, 2),))))
        self.assertEqual(empty.jobs[0].counts["decode_tokens"], 2)
        self.assertEqual(empty.jobs[0].counts["first_tokens_from_prefill"], 0)

    def test_fully_cached_prompt_leaves_input_for_first_output(self):
        trace = Trace("reuse", (Round(5, 2), Round(5, 1, prefix=5)))
        cfg = small_profile()
        arrivals = (Arrival(1, trace),)
        result = self.run_sim(cfg, *arrivals)
        prepared = [e for e in self.events if e["event"] == "kv_prepare"]
        self.assertEqual(prepared[1]["reuse_tokens"], 4)
        self.assertEqual(prepared[1]["new_prefill_tokens"], 1)
        self.assertEqual(result.jobs[0].counts["first_tokens_from_prefill"], 2)
        self.assertEqual(forecasts(cfg, arrivals)[1].remaining[0], result.jobs[0].terminal_at)

    def test_reprefill_reuses_each_completed_chunk(self):
        cfg = small_profile(chunk=2, capacity=8)
        a = Arrival(1, Trace("a", (Round(6, 0, tool_ns=ticks(1)), Round(6, 1, prefix=5))))
        b = Arrival(2, Trace("b", (Round(6, 0),)), at_ns=ticks(0.5))
        result = self.run_sim(cfg, a, b)
        model = Timing(cfg)
        batches = [e for e in self.events if e["event"] == "batch_start" and any(e["restore_tokens"])]
        self.assertEqual([e["restore_tokens"] for e in batches], [[2], [1]])
        self.assertEqual([e["new_tokens"] for e in batches], [[0], [1]])
        self.assertEqual([e["context_tokens"] for e in batches], [[2], [4]])
        self.assertEqual([e["duration_ns"] for e in batches],
                         [model.prefill_ns(((2, 2),)), model.prefill_ns(((4, 2),), finishing=1)])
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 3)
        self.assertEqual(result.jobs[0].counts["first_tokens_from_prefill"], 1)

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


class InferenceBoundTests(ReplayAssertions, unittest.TestCase):
    def assert_bounds(self, cfg, arrivals, flow):
        analytic = lower_bound(cfg, arrivals, flow)
        self.assertGreater(analytic.lower_ns, 0)
        self.assertLessEqual(analytic.lower_ns, flow)
        if find_spec("ortools") is not None:
            cp_sat = lower_bound(cfg, arrivals, flow, method="cp-sat", solve_s=2)
            self.assertLessEqual(analytic.lower_ns, cp_sat.lower_ns)
            self.assertLessEqual(cp_sat.lower_ns, flow)

    def test_bounds_and_conservation_across_shapes(self):
        cases = [("calibrated", small_profile(), (
            Arrival(1, Trace("a", (Round(7, 12), Round(8, 2, prefix=6)))),
            Arrival(2, Trace("b", (Round(5, 8),)), at_ns=ticks(0.05)),
        ))]
        rng = random.Random(70)
        for max_batch in (1, 2, 4):
            for chunk in (1, 4):
                arrivals = tuple(Arrival(i, Trace(str(i), (
                    Round(rng.randrange(6), rng.randrange(5), tool_ns=ticks(0.05)),
                    Round(4, rng.randrange(5), prefix=1),
                )), ticks(i * 0.02)) for i in range(1, 5))
                cfg = replay_profile(max_batch=max_batch, prefill_chunk_tokens=chunk)
                cases.append((f"batch={max_batch},chunk={chunk}", cfg, arrivals))
        for shape, cfg, arrivals in cases:
            with self.subTest(shape=shape):
                flow = total_flow_ns(self.run_sim(cfg, *arrivals))
                self.assert_bounds(cfg, arrivals, flow)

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
        self.assert_bounds(cfg, arrivals, flow)
        work = workload(cfg, arrivals)
        self.assertLess(work[1][0].decode_work_ns, ticks(0.1))
