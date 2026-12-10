from dataclasses import replace
from importlib.util import find_spec
import unittest

from experiment_config import CONFIG
from sim.config import GIB, ticks
from sim.engine import Arrival, Simulator
from sim.offline_oracle import forecasts
from sim.oracle_bound import lower_bound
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
        timing = Timing(REFERENCE)
        batch, start, steps = 3, 21980, 125
        cumulative = [0]
        for i in range(steps):
            cumulative.append(cumulative[-1] + timing.decode_span_ns(batch, start + i * batch))
        for i, elapsed in enumerate(cumulative[1:], 1):
            self.assertEqual(timing.decode_span_ns(batch, start, i), elapsed)
            self.assertEqual(timing.decode_steps_before(batch, start, steps, elapsed), i)
            self.assertEqual(timing.decode_steps_before(batch, start, steps, elapsed - 1), max(1, i - 1))
        contexts = (40959, 40960)
        total = timing.decode_span_ns(2, sum(contexts), 4)
        self.assertEqual(timing.decode_extrapolated(contexts, 4, total),
                         (3, total - timing.decode_span_ns(2, sum(contexts))))
        self.assertGreater(5 / timing.decode_span_ns(5, 5 * 8192), 6 / timing.decode_span_ns(6, 6 * 8192))


class ResourceReplayTests(unittest.TestCase):
    def replay(self, profile, *arrivals):
        self.events = []
        return Simulator(profile, Policy("shared"), arrivals, self.events.append).run()

    def test_global_chunk_budget_first_output_and_zero_prompt(self):
        a = Arrival(1, Trace("a", (Round(6, 3),)))
        b = Arrival(2, Trace("b", (Round(2, 1),)))
        result = self.replay(small_profile(), a, b)
        batches = [e for e in self.events if e["event"] == "batch_start"]
        self.assertEqual([e["tokens"] for e in batches[:2]], [[4], [2, 2]])
        self.assertEqual(batches[1]["context_tokens"], [0, 4])
        self.assertEqual([e["first_output_tokens"] for e in batches[:2]], [0, 2])
        self.assertEqual(batches[2]["context_tokens"], [7])
        self.assertEqual(batches[2]["steps"], 2)
        self.assertEqual([job.counts["decode_tokens"] for job in result.jobs], [3, 1])
        targets = [e["target_bytes"] // REFERENCE.kv_bytes_per_token for e in self.events if e["event"] == "admit"]
        self.assertEqual(targets, [8, 2])
        empty = self.replay(small_profile(), Arrival(1, Trace("empty", (Round(0, 2),))))
        self.assertEqual(empty.jobs[0].counts["decode_tokens"], 2)
        self.assertEqual(empty.jobs[0].counts["first_tokens_from_prefill"], 0)

    def test_fully_cached_prompt_leaves_input_for_first_output(self):
        trace = Trace("reuse", (Round(5, 2), Round(5, 1, prefix=5)))
        cfg = small_profile()
        arrivals = (Arrival(1, trace),)
        result = self.replay(cfg, *arrivals)
        prepared = [e for e in self.events if e["event"] == "kv_prepare"]
        self.assertEqual(prepared[1]["reuse_tokens"], 4)
        self.assertEqual(prepared[1]["new_prefill_tokens"], 1)
        self.assertEqual(result.jobs[0].counts["first_tokens_from_prefill"], 2)
        self.assertEqual(forecasts(cfg, arrivals)[1].remaining[0], result.jobs[0].terminal_at)

    def test_reprefill_reuses_each_completed_chunk(self):
        cfg = small_profile(chunk=2, capacity=8)
        a = Arrival(1, Trace("a", (Round(6, 0, tool_ns=ticks(1)), Round(6, 1, prefix=5))))
        b = Arrival(2, Trace("b", (Round(6, 0),)), at_ns=ticks(0.5))
        result = self.replay(cfg, a, b)
        model = Timing(cfg)
        batches = [e for e in self.events if e["event"] == "batch_start" and any(e["restore_tokens"])]
        self.assertEqual([e["restore_tokens"] for e in batches], [[2], [1]])
        self.assertEqual([e["new_tokens"] for e in batches], [[0], [1]])
        self.assertEqual([e["context_tokens"] for e in batches], [[2], [4]])
        self.assertEqual([e["duration_ns"] for e in batches],
                         [model.prefill_ns(((2, 2),)), model.prefill_ns(((4, 2),), finishing=1)])
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 3)
        self.assertEqual(result.jobs[0].counts["first_tokens_from_prefill"], 1)

    def test_analytic_and_cp_sat_bounds_are_below_replay(self):
        cfg = small_profile()
        arrivals = (Arrival(1, Trace("a", (Round(7, 12), Round(8, 2, prefix=6)))),
                    Arrival(2, Trace("b", (Round(5, 8),)), at_ns=ticks(0.05)))
        flow = total_flow_ns(self.replay(cfg, *arrivals))
        analytic = lower_bound(cfg, arrivals, flow)
        self.assertGreater(analytic.lower_ns, 0)
        self.assertLessEqual(analytic.lower_ns, flow)
        if find_spec("ortools") is not None:
            cp_sat = lower_bound(cfg, arrivals, flow, method="cp-sat", solve_s=2)
            self.assertLessEqual(analytic.lower_ns, cp_sat.lower_ns)
            self.assertLessEqual(cp_sat.lower_ns, flow)
