import csv
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from support import resource_timing

from sim.config import GIB, Profile, ticks
from sim.engine import Arrival, Simulator, _NextReturn
from sim.metrics import measure_run
from sim.offline_oracle import Controller, Recipe, Schedule, forecasts, rollout, search_variant, total_flow_ns
from sim.policies import BELADY_ORACLE, OFFLINE_ORACLE, Policy
from sim.results import write_csv
from sim.trace import Round, Trace


def profile(capacity=200, **overrides):
    return Profile(**(dict(
        dram_gib=capacity / GIB, static_gib=0, kv_bytes_per_token=1,
        resource_timing=resource_timing(), max_batch=2, prefill_chunk_tokens=1024,
        kv_evict_s=0.2, tool_save_s=0.25, tool_write_s=0.3, tool_release_s=0.2,
        tool_read_s=0.5, tool_restore_s=2, tool_restore_peak_mib=0, prefix_fraction=1,
    ) | overrides))


def competing_tails(gap=60):
    owner = Trace("owner", (Round(100, 0, tool_ns=ticks(20)), Round(60, 0, prefix=60)))
    newcomer = Trace("newcomer", (Round(gap, 0),))
    return Arrival(1, owner), Arrival(2, owner), Arrival(3, newcomer, ticks(21))


class NeverUsedKVTests(unittest.TestCase):
    def test_classification_preserves_physical_memory_and_crosses_round_boundary(self):
        trace = Trace("cropped", (
            Round(8, 2, tool_ns=ticks(3)), Round(7, 0, prefix=6, tool_ns=ticks(1)),
        ))
        rows = []
        sim = Simulator(profile(), Policy("shared"), (Arrival(1, trace),), rows.append, measure_memory=True)
        result = sim.run()
        classified = [row for row in rows if row["event"] == "kv_reuse_classified"]
        self.assertEqual([(r["source_turn"], r["reusable_prefix_bytes"], r["never_used_tail_bytes"])
                          for r in classified], [(1, 6, 3), (2, 0, 7)])
        self.assertEqual((classified[0]["kv_resident_bytes"], classified[0]["at_ns"]), (9, ticks(2)))
        submitted, = [r for r in rows if r["event"] == "submit" and r["side"] == "kv" and r["turn"] == 2]
        self.assertEqual((submitted["kv_resident_bytes"], submitted["kv_never_used_bytes"]), (9, 3))
        prepared, = [r for r in rows if r["event"] == "kv_prepare" and r["turn"] == 2]
        self.assertEqual((prepared["reuse_tokens"], prepared["kv_never_used_bytes"]), (6, 0))
        self.assertEqual(result.counters["kv_never_used_byte_ns"], ticks(16))
        self.assertEqual(result.peaks["peak_kv_never_used_bytes"], 7)
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 0)
        self.assertEqual(sim.kv_never_used_bytes, 0)
        for row in rows:
            self.assertLessEqual(0, row["kv_never_used_bytes"])
            self.assertLessEqual(row["kv_never_used_bytes"], row["kv_resident_bytes"] - row["kv_executing_bytes"])
        run, agents = measure_run({"policy": "shared", "dynamic_budget_bytes": sim.capacity}, result)
        self.assertEqual((run["kv_never_used_byte_ns"], run["peak_kv_never_used_bytes"]), (ticks(16), 7))
        self.assertEqual((run["kv_never_used_evicted_bytes"], agents[0]["kv_never_used_evicted_bytes"]), (0, 0))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.csv"
            write_csv(path, [run])
            with path.open() as stream:
                saved, = list(csv.DictReader(stream))
            self.assertEqual(int(saved["kv_never_used_byte_ns"]), ticks(16))

    def test_complete_partial_zero_and_scaled_reuse(self):
        for prefix, fraction, expected in ((8, 1, 0), (6, 1, 2), (0, 1, 8), (6, 0.5, 5)):
            with self.subTest(prefix=prefix, fraction=fraction):
                trace = Trace("boundary", (Round(8, 0, tool_ns=ticks(2)), Round(8, 0, prefix=prefix)))
                rows = []
                result = Simulator(profile(prefix_fraction=fraction), Policy(BELADY_ORACLE),
                                   (Arrival(1, trace),), rows.append, measure_memory=True).run()
                first = next(r for r in rows if r["event"] == "kv_reuse_classified")
                self.assertEqual((first["kv_resident_bytes"], first["kv_never_used_bytes"]), (8, expected))
                self.assertEqual(result.counters["kv_never_used_byte_ns"], expected * ticks(2))
                self.assertEqual(result.jobs[0].counts["reused_prompt_tokens"], int(prefix * fraction))
                self.assertEqual(result.jobs[0].counts["kv_never_used_evicted_bytes"], 0)

    def test_only_belady_combines_tails_instead_of_evicting_an_lru_prefix(self):
        for policy, capacity, expected in (
            (Policy(BELADY_ORACLE), 200, [(1, 40), (2, 20)]),
            (Policy("shared"), 200, [(1, 60)]),
            (Policy("fixed", 50), 400, [(1, 60)]),
            (Policy("relaxed"), 200, []),
        ):
            with self.subTest(policy=policy):
                rows = []
                result = Simulator(profile(capacity), policy, competing_tails(), rows.append).run()
                starts = [r for r in rows if r["event"] == "evict_start"]
                self.assertEqual([(r["job_id"], r["bytes_to_free"]) for r in starts], expected)
                lost = sum(job.counts["reprefill_tokens"] for job in result.jobs)
                self.assertEqual(lost, 20 if policy.name in ("fixed", "shared") else 0)
                self.assertTrue(all(job.outcome == "completed" for job in result.jobs))

    def test_belady_merges_tail_and_prefix_into_one_physical_eviction(self):
        rows = []
        result = Simulator(profile(), Policy(BELADY_ORACLE), competing_tails(90), rows.append).run()
        starts = [r for r in rows if r["event"] == "evict_start"]
        finishes = [r for r in rows if r["event"] == "evict_finish"]
        self.assertEqual([(r["job_id"], r["bytes_to_free"], r["never_used_bytes_to_free"])
                          for r in starts], [(1, 40, 40), (2, 50, 40)])
        self.assertEqual([r["duration_ns"] for r in finishes], [ticks(0.2), ticks(0.2)])
        self.assertEqual([job.counts["reprefill_tokens"] for job in result.jobs], [0, 10, 0])
        self.assertEqual(sum(job.counts["kv_evictions"] for job in result.jobs), 2)
        self.assertEqual(sum(job.counts["kv_never_used_evicted_bytes"] for job in result.jobs), 80)

    def test_tails_share_the_never_group_with_tools_even_when_prefix_is_blocked(self):
        traces = (Trace("tool", (Round(1, 0),), 4, 4), Trace("kv", (Round(100, 0),)))
        sim = Simulator(profile(), Policy(BELADY_ORACLE), tuple(Arrival(i, tr) for i, tr in enumerate(traces, 1)))
        sim.events.clear()
        tool_job, kv_job = sim.jobs
        sim.set_slot(tool_job, "tool", "idle", 4)
        sim.set_slot(kv_job, "kv", "idle", 100)
        sim.set_kv_reuse_limit(kv_job, 60)
        for tool_stamp, kv_stamp, expected in (
            (0, 1, [(1, "tool", 4), (2, "kv", 40), (2, "kv", 60)]),
            (2, 1, [(2, "kv", 40), (1, "tool", 4), (2, "kv", 60)]),
        ):
            tool_job.slots["tool"].last_used = tool_stamp
            kv_job.slots["kv"].last_used = kv_stamp
            candidates = sorted([(tool_job, "tool"), (kv_job, "kv")], key=lambda item: item[0].slots[item[1]].last_used)
            with patch.object(sim, "_forecast_submissions", return_value={
                (1, "tool"): _NextReturn("never"), (2, "kv"): _NextReturn("blocked"),
            }):
                ordered = sim._belady_order(candidates)
            self.assertEqual([(s.job.id, s.side, s.limit_bytes) for s in ordered], expected)

    def test_repeated_token_aligned_evictions_recompute_tail_without_reprefill(self):
        owner = Trace("owner", (Round(8, 0, tool_ns=ticks(4)), Round(5, 0, prefix=5)))
        arrivals = (Arrival(1, owner), *(Arrival(i + 1, Trace(str(i), (Round(i, 0),)), ticks(0.5 + i / 2))
                                       for i in (1, 2, 3)))
        rows = []
        result = Simulator(profile(34, kv_bytes_per_token=4, resource_timing=resource_timing(weight_s=0.1)), Policy(BELADY_ORACLE), arrivals, rows.append).run()
        starts = [r for r in rows if r["event"] == "evict_start" and r["job_id"] == 1]
        finishes = [r for r in rows if r["event"] == "evict_finish" and r["job_id"] == 1]
        self.assertEqual([r["bytes_to_free"] for r in starts], [4, 4, 4])
        self.assertEqual([r["kv_never_used_bytes"] for r in finishes], [8, 4, 0])
        self.assertEqual(result.jobs[0].counts["reused_prompt_tokens"], 5)
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 0)
        self.assertEqual(result.jobs[0].counts["kv_never_used_evicted_bytes"], 12)

    def test_eviction_wait_is_charged_but_terminal_cleanup_is_not_evicted_bytes(self):
        owner = Trace("owner", (Round(8, 0, tool_ns=ticks(0.3)),), 1, 1)
        arrivals = Arrival(1, owner), Arrival(2, Trace("new", (Round(8, 0),)), ticks(1))
        rows = []
        result = Simulator(profile(16, resource_timing=resource_timing(weight_s=0.1)), Policy(BELADY_ORACLE), arrivals, rows.append, measure_memory=True).run()
        terminal = next(r for r in rows if r["event"] == "terminal" and r["job_id"] == 1)
        finish, = [r for r in rows if r["event"] == "evict_finish"]
        self.assertEqual((terminal["kv_resident_bytes"], terminal["kv_never_used_bytes"]), (8, 8))
        self.assertEqual((finish["released_bytes"], finish["terminal_cleanup_bytes"], finish["never_used_released_bytes"]),
                         (8, 7, 1))
        self.assertEqual(result.jobs[0].counts["kv_never_used_evicted_bytes"], 1)
        self.assertEqual(result.counters["kv_never_used_byte_ns"], ticks(3.2))

    def test_cutoff_and_resume_integrate_the_same_occupancy(self):
        trace = Trace("cropped", (Round(8, 0, tool_ns=ticks(2)), Round(6, 0, prefix=6)))
        args = profile(), Policy("shared"), (Arrival(1, trace),)
        uninterrupted = Simulator(*args, measure_memory=True).run()
        sim = Simulator(*args, measure_memory=True)
        self.assertFalse(sim.replay(until=ticks(1)))
        resumed = sim.run()
        self.assertEqual(resumed.counters, uninterrupted.counters)
        self.assertEqual(resumed.peaks, uninterrupted.peaks)


class OfflineNeverUsedKVTests(unittest.TestCase):
    def test_legacy_reclaim_action_uses_original_gap_based_release(self):
        # The second object is entirely unused, so this has a classic one-victim
        # alternative whose explicit byte field can be omitted by old callers.
        owner = Trace("owner", (Round(100, 0, tool_ns=ticks(20)), Round(100, 0, prefix=100)))
        unused = Trace("unused", (Round(100, 0, tool_ns=ticks(20)), Round(100, 0)))
        arrivals = Arrival(1, owner), Arrival(2, unused), Arrival(3, Trace("new", (Round(60, 0),)), ticks(21))
        device, policy = profile(), Policy(OFFLINE_ORACLE)
        candidate, _ = search_variant(device, arrivals, policy, budget=1, replay=False)
        explicit = next(s for s in candidate.neighbors
                        if s.edits[-1].action.kind == "reclaim" and s.edits[-1].action.victims == ((2, "kv"),))
        last = explicit.edits[-1]
        legacy = replace(explicit, edits=explicit.edits[:-1] + (
            replace(last, action=replace(last.action, victim_release_bytes=())),
        ))
        logs = [], []
        results = []
        for schedule, log in zip((explicit, legacy), logs):
            result, _ = rollout(device, arrivals, policy, forecasts(device, arrivals),
                                schedule, collect=False, log=log.append)
            results.append(result)
            evicted, = [r for r in log if r["event"] == "evict_finish"]
            self.assertEqual((evicted["job_id"], evicted["released_bytes"]), (2, 60))
        self.assertEqual(results[0], results[1])

    def test_partial_reclaim_schedule_combines_tails_and_replays_exact_bytes(self):
        device, arrivals, policy = profile(), competing_tails(), Policy(OFFLINE_ORACLE)
        candidate, _ = search_variant(device, arrivals, policy, budget=1, replay=False)
        schedule = next(s for s in candidate.neighbors
                        if s.edits[-1].action.kind == "reclaim"
                        and s.edits[-1].action.victims == ((1, "kv"), (2, "kv"))
                        and s.edits[-1].action.victim_release_bytes == (40, 20))
        first, second = [], []
        results = []
        for log in (first, second):
            result, controller = rollout(device, arrivals, policy, forecasts(device, arrivals),
                                         schedule, collect=False, log=log.append)
            self.assertEqual(controller.applied, len(schedule.edits))
            results.append(result)
        self.assertEqual(first, second)
        self.assertEqual(results[0], results[1])
        self.assertEqual([j.counts["reprefill_tokens"] for j in results[0].jobs], [0, 0, 0])
        starts = [r for r in first if r["event"] == "evict_start"]
        self.assertEqual([(r["job_id"], r["bytes_to_free"]) for r in starts], [(1, 40), (2, 20)])
        self.assertLess(total_flow_ns(results[0]), candidate.flow)
        saved = json.loads(json.dumps(asdict(schedule)))
        self.assertEqual(saved["edits"][-1]["action"]["victim_release_bytes"], [40, 20])

    def test_proactive_tail_eviction_keeps_prefix_and_its_physical_delay(self):
        device, arrivals, policy = profile(), competing_tails(20), Policy(OFFLINE_ORACLE)
        candidate, _ = search_variant(device, arrivals, policy, budget=1, replay=False)
        schedule = next(s for s in candidate.neighbors
                        if s.edits[-1].action.kind == "evict"
                        and s.edits[-1].action.job_id == 1 and s.edits[-1].action.release_bytes == 40)
        rows = []
        result, _ = rollout(device, arrivals, policy, forecasts(device, arrivals), schedule, collect=False, log=rows.append)
        start, = [r for r in rows if r["event"] == "evict_start"]
        finish, = [r for r in rows if r["event"] == "evict_finish"]
        self.assertEqual((start["bytes_to_free"], start["kv_never_used_bytes"]), (40, 80))
        self.assertEqual((finish["released_bytes"], finish["duration_ns"]), (40, ticks(0.2)))
        self.assertEqual(result.jobs[0].counts["reused_prompt_tokens"], 60)
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 0)
        self.assertEqual(result.jobs[0].counts["kv_never_used_evicted_bytes"], 40)

    def test_partial_restore_cost_counts_only_lost_prefix(self):
        device, arrivals, policy = profile(), competing_tails(), Policy(OFFLINE_ORACLE)
        sim = Simulator(device, policy, arrivals)
        controller = Controller(sim, Schedule(Recipe(3)), forecasts(device, arrivals), collect=False)
        sim.events.clear()
        owner = sim.jobs[0]
        sim.set_slot(owner, "kv", "idle", 100)
        sim.set_kv_reuse_limit(owner, 60)
        owner.phase = "tool_execute"
        self.assertEqual(controller.victim_cost(owner, "kv", 40), 0)
        self.assertEqual(controller.victim_cost(owner, "kv", 50), ticks(1))
        self.assertEqual(controller.victim_cost(owner, "kv", 100), ticks(6))
        self.assertEqual(controller.victim_cost(owner, "kv", 10, already_released=40), ticks(1))


if __name__ == "__main__":
    unittest.main()
