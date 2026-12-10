import unittest
from dataclasses import replace
from functools import partial
from threading import Lock
from unittest.mock import patch

from sim.config import GIB, MIB, Profile, ticks
from sim.engine import Arrival, Policy, Simulator
from sim.offline_oracle import search_variant
from sim.policies import BELADY_ORACLE
from sim.trace import Round, ToolCall, Trace


def profile(capacity: int, **overrides) -> Profile:
    base = Profile(
        dram_gib=capacity / GIB,
        static_gib=0,
        kv_bytes_per_token=1,
        prefill_tps=(10, 20),
        decode_tps=(1, 2),
        max_batch=2,
        prefill_chunk_tokens=1024,
        kv_evict_s=0.2,
        tool_save_s=0.25,
        tool_write_s=0.3,
        tool_release_s=0.2,
        tool_read_s=0.5,
        tool_restore_s=2,
        tool_restore_peak_mib=0,
        prefix_fraction=1,
    )
    return replace(base, **overrides)


def window(prompt, output, duration, prefix=0):
    call = ToolCall("terminal", "test-tool", 0, ticks(duration))
    return Round(prompt, output, prefix, ticks(duration), (call,))


def parallel_arrivals(*, together=False, requesting_tools=False):
    idle_tool = Trace("idle_tool", (window(0, 0, 0.1), Round(0, 20)), 4, 4)
    idle_kv = Trace("idle_kv", (window(4, 0, 10), Round(4, 0, 4)), 1, 1)
    newcomer = (Trace("newcomer", (window(4, 0, 1),), 1, 1)
                if requesting_tools else Trace("newcomer", (Round(4, 0),)))
    return (Arrival(1, idle_tool), Arrival(2, idle_kv),
            Arrival(3, newcomer, ticks(1)), Arrival(4, newcomer, ticks(1 if together else 1.05)))


class SimulatorTests(unittest.TestCase):
    def run_case(self, config, policy, *arrivals):
        self.log = []
        if policy.queues_programs:
            result = search_variant(config, arrivals, policy, log=self.log.append).result
        else:
            result = Simulator(config, policy, arrivals, self.log.append).run()
        caps = policy.caps(config.capacity)
        previous_time = 0
        for row in self.log:
            sides = {
                side: sum(row[f"{side}_{field}_bytes"] for field in ("resident", "reserved", "held"))
                for side in ("kv", "tool")
            }
            self.assertGreaterEqual(row["at_ns"], previous_time)
            self.assertGreaterEqual(min(sides.values()), 0)
            if policy.name != "relaxed":
                self.assertLessEqual(sum(sides.values()), config.capacity)
            if caps is not None:
                self.assertLessEqual(sides["kv"], caps["kv"])
                self.assertLessEqual(sides["tool"], caps["tool"])
            previous_time = row["at_ns"]
        self.assertEqual(self.log[-1]["event"], "drained")
        self.assertEqual(self.log[-1]["kv_resident_bytes"] + self.log[-1]["tool_resident_bytes"], 0)
        return result

    def events(self, name, **fields):
        return [row for row in self.log if row["event"] == name
                and all(row.get(field) == value for field, value in fields.items())]

    def test_batched_and_continuous_decode(self):
        a = Trace("a", (Round(4, 4),))
        b = Trace("b", (Round(4, 2),))
        c = Trace("c", (Round(0, 1),))
        result = self.run_case(
            profile(40), Policy("shared"), Arrival(1, a), Arrival(2, b), Arrival(3, c, ticks(1)),
        )
        self.assertEqual([job.terminal_at for job in result.jobs], [ticks(4.4), ticks(3.4), ticks(2.4)])
        prefill = self.events("batch_start", batch="prefill")
        self.assertEqual(prefill[0]["job_ids"], [1, 2])
        self.assertEqual(prefill[0]["duration_ns"], ticks(0.4))
        decode = self.events("batch_start", batch="decode")
        self.assertEqual([row["job_ids"] for row in decode], [[1, 2], [3, 1], [2, 1], [1]])
        self.assertEqual(decode[1]["kv_executing_bytes"], 5)
        self.assertEqual(decode[1]["kv_resident_bytes"], 10)
        self.assertEqual(result.counters["max_decode_batch"], 2)
        self.assertEqual(result.counters["decode_batches"], 4)

    def test_retains_private_prefix_between_rounds(self):
        trace = Trace("retained", (window(8, 1, 2), Round(10, 0, 7)), 1, 2)
        result = self.run_case(profile(20), Policy("shared"), Arrival(1, trace))
        job = result.jobs[0]
        self.assertEqual(job.outcome, "completed")
        self.assertEqual(job.counts["prefill_tokens"], 11)
        self.assertEqual(job.counts["reused_prompt_tokens"], 7)
        self.assertEqual(job.counts["reprefill_tokens"], 0)
        self.assertEqual(job.terminal_at, ticks(4.1))
        self.assertEqual(self.events("tool_start")[0]["kv_resident_bytes"], 9)
        self.assertEqual(self.events("tool_start")[0]["kv_executing_bytes"], 0)
        self.assertEqual(self.events("tool_start")[0]["tool_resident_bytes"], 2)
        self.assertEqual(self.events("tool_start")[0]["tool_inflight_bytes"], 2)
        self.assertEqual(self.events("tool_finish")[0]["tool_inflight_bytes"], 0)

    def test_fixed_strands_free_capacity_with_individually_feasible_requests(self):
        job_trace = Trace("inference", (Round(6, 0),))
        arrivals = (Arrival(1, job_trace), Arrival(2, job_trace))
        fixed = self.run_case(profile(16), Policy("fixed", 50), *arrivals)
        self.assertEqual(fixed.jobs[1].times["kv_memory_wait"], ticks(0.6))
        blocked = self.events("memory_blocked", partition_stranded=True)
        self.assertEqual([(e["side_free_bytes"], e["total_free_bytes"]) for e in blocked], [(2, 10)])
        shared = self.run_case(profile(16), Policy("shared"), *arrivals)
        self.assertEqual(shared.jobs[1].times["kv_memory_wait"], 0)
        self.assertEqual(shared.jobs[1].terminal_at, ticks(0.6))
        self.assertEqual(fixed.jobs[1].terminal_at, ticks(1.2))

    def test_reprefill_is_exclusive_and_distinct_from_new_prefill(self):
        a = Trace("evicted", (window(8, 0, 2), Round(6, 0, 5)), 1, 1)
        b = Trace("uses_all_reclaimable_kv", (Round(15, 0),))
        c = Trace("arrives_during_reprefill", (Round(1, 0),))
        result = self.run_case(
            profile(16), Policy("shared"), Arrival(1, a), Arrival(2, b, ticks(1)), Arrival(3, c, ticks(2.9)),
        )
        start, = self.events("evict_start", side="kv")
        finish, = self.events("evict_finish", side="kv")
        self.assertEqual(start["kv_resident_bytes"], 8)
        self.assertEqual(finish["at_ns"] - start["at_ns"], ticks(0.2))
        self.assertEqual(finish["released_bytes"], 8)
        b_admit, = self.events("admit", job_id=2)
        self.assertEqual(b_admit["at_ns"], finish["at_ns"])
        restore, = self.events("reprefill_start")
        restored, = self.events("reprefill_finish")
        self.assertEqual(restore["tokens"], 5)
        self.assertEqual(restored["at_ns"] - restore["at_ns"], ticks(0.5))
        batches = self.events("batch_start")
        self.assertFalse(any(restore["at_ns"] <= row["at_ns"] < restored["at_ns"] for row in batches))
        self.assertEqual(result.jobs[0].counts["prefill_tokens"], 9)
        self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 5)
        self.assertEqual(result.jobs[2].counts["gpu_wait_during_reprefill_ns"], ticks(0.4))

    def test_small_gap_preserves_a_reusable_kv_prefix(self):
        victim = Trace("victim", (window(8, 0, 2), Round(6, 0, 5)), 1, 1)
        newcomer = Trace("newcomer", (Round(8, 0),))
        for policy, capacity in ((Policy("shared"), 16), (Policy("fixed", 50), 30)):
            with self.subTest(policy=policy.name):
                result = self.run_case(
                    profile(capacity), policy, Arrival(1, victim), Arrival(2, newcomer, ticks(1)),
                )
                start, = self.events("evict_start", side="kv")
                finish, = self.events("evict_finish", side="kv")
                admit, = self.events("admit", job_id=2)
                self.assertEqual((start["bytes_to_free"], start["kv_resident_bytes"]), (1, 8))
                self.assertEqual((finish["released_bytes"], finish["kv_resident_bytes"]), (1, 7))
                self.assertEqual(finish["at_ns"] - start["at_ns"], ticks(0.2))
                self.assertEqual(finish["at_ns"], admit["at_ns"])
                self.assertEqual(result.jobs[0].counts["reused_prompt_tokens"], 5)
                self.assertEqual(result.jobs[0].counts["reprefill_tokens"], 0)

    def test_repeated_partial_evictions_round_to_tokens_and_restore_only_missing_prefix(self):
        victim = Trace("victim", (window(8, 0, 2), Round(8, 0, 8)), 1, 1)
        one_token = Trace("one_token", (Round(1, 0),))
        two_tokens = Trace("two_tokens", (Round(2, 0),))
        result = self.run_case(
            profile(34, kv_bytes_per_token=4), Policy("shared"), Arrival(1, victim),
            Arrival(2, one_token, ticks(1)), Arrival(3, two_tokens, ticks(1.5)),
        )
        starts = self.events("evict_start", job_id=1, side="kv")
        self.assertEqual([(row["bytes_to_free"], row["kv_held_bytes"]) for row in starts], [(4, 1), (4, 5)])
        finishes = self.events("evict_finish", job_id=1, side="kv")
        self.assertEqual(
            [(row["released_bytes"], row["kv_resident_bytes"], row["kv_held_bytes"]) for row in finishes],
            [(4, 28, 4), (4, 24, 8)],
        )
        prepare, = self.events("kv_prepare", job_id=1, turn=2)
        self.assertEqual((prepare["reuse_tokens"], prepare["restore_tokens"], prepare["new_prefill_tokens"]),
                         (6, 2, 0))
        job = result.jobs[0]
        self.assertEqual((job.counts["prefill_tokens"], job.counts["reused_prompt_tokens"],
                          job.counts["reprefill_tokens"]), (8, 6, 2))

    def test_partial_eviction_cleans_up_victim_that_terminates_midflight(self):
        victim = Trace("victim", (window(8, 0, 0.3),), 1, 1)
        newcomer = Trace("newcomer", (Round(8, 0),))
        result = self.run_case(
            profile(16), Policy("shared"), Arrival(1, victim), Arrival(2, newcomer, ticks(1)),
        )
        start, = self.events("evict_start", job_id=1, side="kv")
        terminal, = self.events("terminal", job_id=1)
        finish, = self.events("evict_finish", job_id=1, side="kv")
        self.assertEqual(start["bytes_to_free"], 1)
        self.assertLess(start["at_ns"], terminal["at_ns"])
        self.assertLess(terminal["at_ns"], finish["at_ns"])
        self.assertEqual(terminal["kv_resident_bytes"], 8)
        self.assertEqual((finish["released_bytes"], finish["terminal_cleanup_bytes"]), (8, 7))
        self.assertEqual(finish["kv_held_bytes"], 8)
        self.assertEqual(result.jobs[0].slots["kv"].state, "closed")
        self.assertEqual(result.jobs[1].outcome, "completed")

    def test_save_write_release_and_nonblocking_restore(self):
        a = Trace("restore", (window(0, 0, 1), window(0, 10, 1)), 6, 8)
        b = Trace("displaces_a", (window(0, 0, 1),), 6, 8)
        c = Trace("inference", (Round(1, 1),))
        result = self.run_case(
            profile(100, tool_restore_peak_mib=9 / MIB), Policy("fixed", 90),
            Arrival(1, a), Arrival(2, b, ticks(2)), Arrival(3, c, ticks(11.5)),
        )
        start, = self.events("evict_start", side="tool")
        finish, = self.events("evict_finish", side="tool")
        self.assertEqual(start["tool_resident_bytes"], 6)
        self.assertEqual(finish["at_ns"] - start["at_ns"], ticks(0.75))
        self.assertEqual(self.events("tool_start", job_id=2)[0]["at_ns"], ticks(2.75))
        restore, = self.events("tool_restore_start")
        restored, = self.events("tool_restore_finish")
        self.assertEqual(restore["tool_resident_bytes"], 9)
        self.assertEqual(restore["tool_inflight_bytes"], 9)
        self.assertEqual(restored["at_ns"] - restore["at_ns"], ticks(2.5))
        self.assertLess(result.jobs[2].terminal_at, restored["at_ns"])
        self.assertGreater(result.jobs[2].terminal_at, restore["at_ns"])
        write, = self.events("checkpoint_io_enqueue", direction="write")
        read, = self.events("checkpoint_io_enqueue", direction="read")
        self.assertEqual(write["end_ns"] - write["start_ns"], ticks(0.3))
        self.assertEqual(read["end_ns"] - read["start_ns"], ticks(0.5))
        self.assertEqual(read["restore_resident_bytes"], 9)

    def test_checkpoint_writes_share_fifo_channel(self):
        a = Trace("small", (window(0, 0, 1), Round(0, 20)), 3, 4)
        b = Trace("large", (window(0, 0, 1),), 0, 9)
        result = self.run_case(
            profile(100), Policy("fixed", 90),
            Arrival(1, a), Arrival(2, a), Arrival(3, b, ticks(2)),
        )
        writes = self.events("checkpoint_io_enqueue", direction="write")
        self.assertEqual([row["job_id"] for row in writes], [1, 2])
        self.assertEqual(writes[0]["end_ns"], writes[1]["start_ns"])
        self.assertEqual(result.counters["checkpoint_disk_queue_ns"], ticks(0.3))
        self.assertEqual(self.events("tool_start", job_id=3)[0]["at_ns"], ticks(3.05))

    def test_shared_can_reclaim_own_kv_for_tool_with_a_real_hard_cap(self):
        big = Trace("hard_cap", (Round(12, 0),))
        over = self.run_case(profile(10), Policy("shared"), Arrival(1, big))
        self.assertEqual(over.jobs[0].outcome, "kv_allocation_exceeds_cap")
        trace = Trace("tool_after_inference", (window(6, 0, 1),), 5, 5)
        shared = self.run_case(profile(10), Policy("shared"), Arrival(1, trace))
        self.assertEqual(shared.jobs[0].outcome, "completed")
        evicted, = self.events("evict_finish", requester_side="tool", side="kv", job_id=1)
        self.assertEqual(evicted["requester_id"], 1)
        self.assertEqual(evicted["released_bytes"], 1)
        self.assertEqual(self.events("admit", side="tool")[0]["at_ns"], evicted["at_ns"])
        self.assertEqual(shared.counters["tool_request_kv_evictions"], 1)
        separate = self.run_case(profile(12), Policy("fixed", 40), Arrival(1, trace))
        self.assertEqual(separate.jobs[0].outcome, "kv_allocation_exceeds_cap")
        self.assertTrue(self.events("over_cap")[0]["partition_stranded"])
        waived = self.run_case(profile(10), Policy("relaxed"), Arrival(1, trace))
        self.assertEqual(waived.jobs[0].outcome, "completed")
        self.assertGreater(waived.peaks["charged_bytes"], 10)

    def test_global_lru_uses_both_sides_and_waits_for_physical_release(self):
        a = Trace("idle_tool", (window(4, 0, 1), Round(0, 6)), 4, 4)
        b = Trace("idle_kv", (window(3, 0, 3),), 1, 1)
        c = Trace("needs_both", (Round(11, 0),))
        result = self.run_case(
            profile(18), Policy("shared"), Arrival(1, a), Arrival(2, b), Arrival(3, c, ticks(1.5)),
        )
        reclaim, = self.events("reclaim_start")
        self.assertEqual(reclaim["victims"], [{"job_id": 2, "side": "kv"}, {"job_id": 1, "side": "tool"}])
        releases = self.events("evict_finish", requester_side="kv")
        self.assertEqual([row["at_ns"] for row in releases], [ticks(1.7), ticks(2.25)])
        self.assertEqual([row["released_bytes"] for row in releases], [3, 4])
        admitted, = self.events("admit", job_id=3)
        self.assertEqual(admitted["at_ns"], releases[-1]["at_ns"])
        self.assertEqual(admitted["request_order"], reclaim["request_order"])
        self.assertEqual(result.counters["kv_request_tool_evictions"], 1)

    def test_global_reclaims_overlap_and_admit_in_completion_order(self):
        for policy in (Policy("shared"), Policy(BELADY_ORACLE)):
            with self.subTest(policy=policy.name):
                result = self.run_case(profile(30), policy, *parallel_arrivals())
                starts = self.events("reclaim_start")
                self.assertEqual([(row["job_id"], row["at_ns"]) for row in starts],
                                 [(3, ticks(1)), (4, ticks(1.05))])
                self.assertEqual([row["victims"] for row in starts],
                                 [[{"job_id": 1, "side": "tool"}], [{"job_id": 2, "side": "kv"}]])
                admits = [row for row in self.events("admit") if row["job_id"] in (3, 4)]
                self.assertEqual([(row["job_id"], row["at_ns"]) for row in admits],
                                 [(4, ticks(1.25)), (3, ticks(1.75))])
                for row in admits:
                    self.assertEqual(row["tail_wait_ns"], 0)
                    self.assertFalse(row["resident_bypass"])
                    self.assertFalse(row.get("oracle_bypass", False))
                self.assertEqual(result.jobs[2].counts["fifo_head_wait_ns"], ticks(0.75))
                self.assertEqual(result.jobs[3].counts["fifo_head_wait_ns"], ticks(0.2))
                for job in result.jobs:
                    self.assertEqual(job.outcome, "completed")
                    self.assertEqual(job.counts["fifo_tail_wait_ns"] + job.counts["fifo_head_wait_ns"],
                                     job.times["kv_memory_wait"] + job.times["tool_memory_wait"])
                events = self.log
                self.assertEqual(self.run_case(profile(30), policy, *parallel_arrivals()), result)
                self.assertEqual(self.log, events)

    def test_parallel_reclaims_complete_at_same_time_in_request_order(self):
        for duration in (0, 0.2):
            with self.subTest(duration=duration):
                self.run_case(profile(30, kv_evict_s=duration, tool_save_s=0,
                                      tool_write_s=0, tool_release_s=duration),
                              Policy("shared"), *parallel_arrivals(together=True))
                starts = self.events("reclaim_start")
                self.assertEqual([row["job_id"] for row in starts], [3, 4])
                self.assertEqual([row["at_ns"] for row in starts], [ticks(1)] * 2)
                admits = [row for row in self.events("admit") if row["job_id"] in (3, 4)]
                self.assertEqual([row["job_id"] for row in admits], [3, 4])
                self.assertEqual([row["at_ns"] for row in admits], [ticks(1 + duration)] * 2)

    def test_over_cap_request_behind_inflight_reclaims_does_not_remove_their_owners(self):
        arrivals = parallel_arrivals() + (Arrival(5, Trace("too_big", (Round(31, 0),)), ticks(1.1)),)
        result = self.run_case(profile(30), Policy("shared"), *arrivals)
        self.assertEqual(result.jobs[4].outcome, "kv_allocation_exceeds_cap")
        self.assertEqual(result.jobs[4].terminal_at, ticks(1.1))
        self.assertTrue(all(job.outcome == "completed" for job in result.jobs[:4]))
        self.assertEqual(len(self.events("reclaim_start")), 2)

    def test_belady_forecast_copies_multiple_inflight_reclaims_and_preserves_barriers(self):
        rows = []
        sim = Simulator(profile(30), Policy(BELADY_ORACLE),
                        parallel_arrivals(requesting_tools=True), rows.append)
        self.assertFalse(sim.replay(until=ticks(1.1)))
        self.assertEqual(len(sim.reclaims), 2)
        before = (list(rows), list(sim.events), dict(sim.held), dict(sim.counters))
        with patch.object(Simulator, "start_eviction", side_effect=AssertionError("forecast evicted")):
            prediction = sim._forecast_submissions({(3, "tool"), (4, "tool"), (2, "kv")})
        self.assertEqual(prediction[3, "tool"].state, "blocked")
        self.assertEqual(prediction[4, "tool"].state, "blocked")
        self.assertEqual(prediction[2, "kv"].state, "known")
        self.assertEqual(prediction[2, "kv"].submitted_at, ticks(10.4))
        self.assertEqual((rows, sim.events, dict(sim.held), dict(sim.counters)), before)
        self.assertEqual([reclaim.remaining for reclaim in sim.reclaims.values()], [1, 1])
        self.assertEqual(sim.jobs[0].slots["tool"].state, "evicting")
        self.assertEqual(sim.jobs[1].slots["kv"].state, "evicting")

    def test_belady_ranks_both_sides_then_reclaims_only_the_kv_shortfall(self):
        idle_tool = Trace("idle_tool", (window(4, 0, 1), window(0, 6, 1)), 4, 4)
        idle_kv = Trace("idle_kv", (window(3, 0, 3), Round(3, 0, 3)), 1, 1)
        newcomer = Trace("newcomer", (Round(9, 0),))
        arrivals = (Arrival(1, idle_tool), Arrival(2, idle_kv), Arrival(3, newcomer, ticks(1.5)))
        self.run_case(profile(18), Policy("shared"), *arrivals)
        lru, = self.events("reclaim_start", job_id=3)
        self.assertEqual(lru["victims"], [{"job_id": 2, "side": "kv"}, {"job_id": 1, "side": "tool"}])

        result = self.run_case(profile(18), Policy(BELADY_ORACLE), *arrivals)
        reclaim, = self.events("reclaim_start", job_id=3)
        self.assertEqual(reclaim["victims"], [{"job_id": 1, "side": "tool"}, {"job_id": 2, "side": "kv"}])
        evictions = self.events("evict_start", request_order=reclaim["request_order"])
        self.assertEqual([(row["side"], row["bytes_to_free"]) for row in evictions], [("tool", 4), ("kv", 1)])
        finishes = self.events("evict_finish", request_order=reclaim["request_order"])
        admitted, = self.events("admit", job_id=3)
        self.assertEqual(admitted["at_ns"], max(row["at_ns"] for row in finishes))
        self.assertTrue(all(job.outcome == "completed" for job in result.jobs))

    def test_belady_prioritizes_objects_without_a_future_request(self):
        idle_tool = Trace("idle_tool", (window(4, 0, 1), Round(0, 6)), 4, 4)
        idle_kv = Trace("idle_kv", (window(3, 0, 9), Round(3, 0, 3)), 1, 1)
        newcomer = Trace("newcomer", (Round(6, 0),))
        result = self.run_case(
            profile(18), Policy(BELADY_ORACLE), Arrival(1, idle_tool),
            Arrival(2, idle_kv), Arrival(3, newcomer, ticks(1.5)),
        )
        reclaim, = self.events("reclaim_start", job_id=3)
        self.assertEqual(reclaim["victims"], [{"job_id": 1, "side": "tool"}])
        self.assertFalse(self.events("submit", job_id=1, side="tool", turn=2))
        self.assertEqual(result.jobs[1].counts["reused_prompt_tokens"], 3)

    def test_belady_protects_a_pending_request_before_forecast_requests(self):
        idle_tool = Trace("idle_tool", (window(4, 0, 1), window(0, 6, 1)), 4, 4)
        pending_kv = Trace("pending_kv", (window(3, 0, 3), Round(9, 0, 3)), 0, 5)
        newcomer = Trace("newcomer", (Round(9, 0),))
        self.run_case(
            profile(18), Policy(BELADY_ORACLE), Arrival(1, idle_tool),
            Arrival(2, pending_kv), Arrival(3, newcomer, ticks(1.5)),
        )
        reclaim, = self.events("reclaim_start", job_id=3)
        queued, = self.events("submit", job_id=2, side="kv", turn=2)
        admitted, = self.events("admit", job_id=2, side="kv", turn=2)
        self.assertEqual(queued["at_ns"], reclaim["at_ns"])
        self.assertGreater(admitted["at_ns"], reclaim["at_ns"])
        self.assertEqual(reclaim["victims"], [{"job_id": 1, "side": "tool"}])

    def test_belady_breaks_equal_submission_times_by_request_order(self):
        warm = Trace("warm", (window(4, 0, 3), Round(4, 0, 4)), 1, 1)
        newcomer = Trace("newcomer", (Round(8, 0),))
        result = self.run_case(
            profile(16), Policy(BELADY_ORACLE), Arrival(1, warm),
            Arrival(2, warm), Arrival(3, newcomer, ticks(1)),
        )
        reclaim, = self.events("reclaim_start", job_id=3)
        first, second = self.events("submit", side="kv", turn=2)
        self.assertEqual(first["at_ns"], second["at_ns"])
        self.assertLess(first["request_order"], second["request_order"])
        self.assertEqual(reclaim["victims"], [{"job_id": second["job_id"], "side": "kv"}])
        self.assertEqual(result.jobs[1].counts["reused_prompt_tokens"], 2)

    def test_belady_forecast_isolated_with_inflight_gpu_and_checkpoint_read(self):
        tool_job = Trace("restoring", (window(0, 0, 1), Round(0, 0)), 4, 6)
        gpu_job = Trace("decoding", (window(0, 4, 1),))
        rows = []

        def emit(lock, row):
            with lock:
                rows.append(row)

        sim = Simulator(
            profile(16), Policy(BELADY_ORACLE), (Arrival(1, tool_job), Arrival(2, gpu_job)),
            partial(emit, Lock()), measure_memory=True,
        )
        sim.set_slot(sim.jobs[0], "tool", "evicted", 0)
        self.assertFalse(sim.replay(until=ticks(0.25)))
        self.assertEqual(sim.jobs[0].slots["tool"].state, "restoring")
        self.assertEqual([job.id for job in sim.gpu_batch], [2])
        queued_events = sim.events.copy()
        counters = sim.counters.copy()
        logged = rows.copy()
        projected = sim._forecast_submissions({(1, "kv"), (2, "tool")})
        self.assertEqual(sim.now, ticks(0.25))
        self.assertEqual(sim.events, queued_events)
        self.assertEqual(sim.counters, counters)
        self.assertEqual(rows, logged)
        self.assertEqual(sim.jobs[0].turn, 0)
        self.assertEqual(sim.jobs[1].decode_left, 4)
        self.assertEqual({value.state for value in projected.values()}, {"known"})
        self.assertEqual({key: value.submitted_at for key, value in projected.items()},
                         {(1, "kv"): ticks(3.5), (2, "tool"): ticks(4)})

        sim.run()
        self.log = rows
        self.assertEqual(len(self.events("checkpoint_io_finish", direction="read")), 1)
        self.assertEqual(len(self.events("terminal")), 2)
        for (job_id, side), prediction in projected.items():
            submit, = self.events("submit", job_id=job_id, side=side, at_ns=prediction.submitted_at)
            self.assertEqual(submit["request_order"], prediction.order)

    def belady_ordering_snapshot(self, target):
        never = Trace("no_more_tools", (Round(1, 0),))
        far = Trace("far_kv", (window(2, 0, 8), Round(2, 0, 2)))
        near = Trace("near_kv", (window(2, 0, 3), Round(2, 0, 2)))
        pending = Trace("pending_kv", (Round(8, 0, 2),))
        blocked = Trace("blocked_tool", (window(4, 0, 1),), 2, 2)
        newcomer = Trace("newcomer", (Round(target, 0),))
        sim = Simulator(
            profile(12), Policy(BELADY_ORACLE),
            tuple(Arrival(i, trace) for i, trace in enumerate((never, far, near, pending, blocked, blocked, newcomer), 1)),
            self.log.append,
        )
        # Model a decision point with warm idle resources and two running tools.
        sim.events.clear()
        for job, side in zip(sim.jobs[:6], ("tool", "kv", "kv", "kv", "tool", "tool")):
            sim.set_slot(job, side, "idle", 2)
        sim.jobs[4].slots["tool"].last_used = 2
        sim.jobs[5].slots["tool"].last_used = 1
        sim.start_tool(sim.jobs[1])
        sim.start_tool(sim.jobs[2])
        for job in (sim.jobs[6], sim.jobs[3], sim.jobs[0], sim.jobs[4], sim.jobs[5]):
            sim.submit(job, "kv")
        return sim

    def test_belady_orders_never_future_pending_then_blocked_lru(self):
        expected = [(1, "tool"), (2, "kv"), (3, "kv"), (4, "kv"), (6, "tool"), (5, "tool")]
        for target in (6, 8, 10, 12):
            with self.subTest(target=target):
                self.log = []
                sim = self.belady_ordering_snapshot(target)
                head = sim.waiting["global"][0]
                candidates = sim.eviction_candidates(head)
                predicted = sim._forecast_submissions({(job.id, side) for job, side in candidates})
                self.assertEqual(predicted[1, "tool"].state, "never")
                self.assertEqual(predicted[2, "kv"].submitted_at, ticks(8))
                self.assertEqual(predicted[3, "kv"].submitted_at, ticks(3))
                self.assertEqual(predicted[4, "kv"].submitted_at, 0)
                self.assertEqual([predicted[i, "tool"].state for i in (5, 6)], ["blocked", "blocked"])
                ordered = sim._belady_order(candidates)
                self.assertEqual([(slice_.job.id, slice_.side) for slice_ in ordered], expected)
                self.assertTrue(sim.try_admit(head))
                reclaim, = self.events("reclaim_start")
                self.assertEqual([(victim["job_id"], victim["side"]) for victim in reclaim["victims"]],
                                 expected[:target // 2])

    def test_belady_forecast_never_relaxes_evicts_or_fails_blocked_jobs(self):
        self.log = []
        sim = self.belady_ordering_snapshot(10)
        before_events = sim.events.copy()
        before_waiting = tuple(sim.waiting["global"])
        before_log = self.log.copy()
        with patch("sim.engine.Policy", side_effect=AssertionError("forecast changed policy")), \
                patch.object(Simulator, "start_eviction", side_effect=AssertionError("forecast evicted")), \
                patch.object(Simulator, "fail_blocked_requests", side_effect=AssertionError("forecast failed jobs")):
            prediction = sim._forecast_submissions({(1, "tool"), (2, "kv"), (5, "tool")})
        self.assertEqual(prediction[1, "tool"].state, "never")
        self.assertEqual(prediction[2, "kv"].state, "known")
        self.assertEqual(prediction[5, "tool"].state, "blocked")
        self.assertEqual(sim.events, before_events)
        self.assertEqual(tuple(sim.waiting["global"]), before_waiting)
        self.assertEqual(self.log, before_log)
        self.assertTrue(all(job.terminal_at is None for job in sim.jobs))

    def test_belady_all_blocked_falls_back_to_lru_with_stable_ties(self):
        warm = Trace("warm_tool", (window(2, 0, 1),), 2, 2)
        for timestamps, expected in (((1, 0), [2, 1]), ((0, 0), [1, 2])):
            with self.subTest(timestamps=timestamps):
                sim = Simulator(profile(4), Policy(BELADY_ORACLE), (Arrival(1, warm), Arrival(2, warm)))
                sim.events.clear()
                for job, last_used in zip(sim.jobs, timestamps):
                    sim.set_slot(job, "tool", "idle", 2)
                    job.slots["tool"].last_used = last_used
                    sim.submit(job, "kv")
                candidates = sim.eviction_candidates(sim.waiting["global"][0])
                self.assertEqual([result.state for result in sim._forecast_submissions({(1, "tool"), (2, "tool")}).values()],
                                 ["blocked", "blocked"])
                self.assertEqual([slice_.job.id for slice_ in sim._belady_order(candidates)], expected)

    def test_belady_forecast_does_not_unblock_after_natural_release(self):
        warm = Trace("warm_tool", (window(2, 0, 1), Round(4, 0, 2), window(8, 0, 1, 4)), 2, 2)
        releasing = Trace("releasing", (Round(0, 8), window(2, 0, 1, 1)))
        sim = Simulator(profile(14), Policy(BELADY_ORACLE), (Arrival(1, warm), Arrival(2, releasing)))
        self.assertFalse(sim.replay(until=ticks(1.3)))
        self.assertEqual(sim.jobs[0].turn, 1)
        self.assertEqual(sim.jobs[0].slots["tool"].state, "idle")
        admitted = []
        start_request = Simulator.start_request

        def track(snapshot, request, target, **kwargs):
            admitted.append((request.job.id, request.job.turn))
            start_request(snapshot, request, target, **kwargs)

        with patch.object(Simulator, "start_request", track):
            prediction = sim._forecast_submissions({(1, "tool"), (2, "tool")})
        self.assertEqual(prediction[1, "tool"].state, "blocked")
        self.assertIsNone(prediction[1, "tool"].submitted_at)
        self.assertEqual(prediction[2, "tool"].state, "known")
        self.assertEqual(prediction[2, "tool"].submitted_at, ticks(8.5))
        self.assertNotIn((1, 2), admitted)
        self.assertIn((2, 1), admitted)

    def test_belady_forecast_allows_intermediate_admission_without_eviction(self):
        warm = Trace("warm_tool", (window(2, 0, 1), Round(4, 0, 2), window(8, 0, 1, 4)), 2, 2)
        sim = Simulator(profile(10), Policy(BELADY_ORACLE), (Arrival(1, warm),))
        self.assertFalse(sim.replay(until=ticks(1.3)))
        prediction = sim._forecast_submissions({(1, "tool")})[1, "tool"]
        self.assertEqual(prediction.state, "known")
        self.assertEqual(prediction.submitted_at, ticks(1.8))
        rows = []
        sim.log = rows.append
        sim.run()
        submit, = [row for row in rows if row["event"] == "submit" and row["side"] == "tool"]
        self.assertEqual((submit["at_ns"], submit["request_order"]), (prediction.submitted_at, prediction.order))
        self.assertFalse(any(row["event"] == "evict_start" for row in rows))

    def test_belady_forecast_checks_resident_bypass_before_fifo_blocking(self):
        anchor = Trace("anchor", (Round(0, 8),))
        head = Trace("head", (Round(7, 0),))
        # A complete prefix still cannot bypass when its growth exceeds free space.
        # An incomplete prefix cannot bypass even when its growth fits.
        for prompt, prefix, expected in ((5, 4, "known"), (6, 4, "blocked"), (5, 5, "blocked")):
            with self.subTest(prompt=prompt, prefix=prefix):
                warm = Trace("warm_tool", (window(4, 0, 2), window(prompt, 0, 1, prefix)), 1, 1)
                sim = Simulator(
                    profile(14), Policy(BELADY_ORACLE),
                    (Arrival(1, warm), Arrival(2, anchor), Arrival(3, head, ticks(1))),
                )
                self.assertFalse(sim.replay(until=ticks(2.3)))
                prediction = sim._forecast_submissions({(1, "tool")})[1, "tool"]
                self.assertEqual(prediction.state, expected)
                if expected == "known":
                    self.assertEqual(prediction.submitted_at, ticks(2.5))

    def test_belady_forecast_blocks_dependency_on_inflight_eviction(self):
        warm = Trace("warm_tool", (window(6, 0, 1, 4),), 2, 2)
        newcomer = Trace("newcomer", (Round(2, 0),))
        sim = Simulator(profile(6), Policy(BELADY_ORACLE), (Arrival(1, warm), Arrival(2, newcomer)))
        sim.events.clear()
        sim.set_slot(sim.jobs[0], "kv", "idle", 4)
        sim.set_slot(sim.jobs[0], "tool", "idle", 2)
        sim.submit(sim.jobs[1], "kv")
        sim.submit(sim.jobs[0], "kv")
        sim.start_reclaim(sim.waiting["global"][0], 2, 0, [(sim.jobs[0], "kv")])
        prediction = sim._forecast_submissions({(1, "tool")})[1, "tool"]
        self.assertEqual(prediction.state, "blocked")
        self.assertEqual(sim.jobs[0].slots["kv"].state, "evicting")
        self.assertEqual(sim.reclaims[sim.waiting["global"][0].order].remaining, 1)

    def test_fifo_blocks_a_smaller_cold_request_behind_head(self):
        anchor = Trace("anchor", (Round(0, 8),))
        head = Trace("head", (Round(6, 0),))
        tail = Trace("tail", (Round(2, 0),))
        result = self.run_case(
            profile(10), Policy("shared"), Arrival(1, anchor),
            Arrival(2, head, ticks(1)), Arrival(3, tail, ticks(2)),
        )
        admitted = self.events("admit")
        self.assertEqual([row["job_id"] for row in admitted], [1, 2, 3])
        self.assertEqual(admitted[-1]["at_ns"], ticks(8))
        self.assertEqual(result.jobs[2].counts["fifo_tail_wait_ns"], ticks(6))
        self.assertFalse(self.events("evict_start"))

    def test_resident_kv_bypasses_only_when_its_increment_fits(self):
        anchor = Trace("anchor", (Round(0, 8),))
        head = Trace("head", (Round(7, 0),))
        for prompt, prefix, expect_bypass in ((5, 4, True), (6, 4, False), (5, 0, False)):
            with self.subTest(prompt=prompt, prefix=prefix):
                warm = Trace("warm_kv", (window(4, 0, 2), Round(prompt, 0, prefix)), 1, 1)
                self.run_case(
                    profile(14), Policy("shared"), Arrival(1, warm),
                    Arrival(2, anchor), Arrival(3, head, ticks(1)),
                )
                admitted, = self.events("admit", job_id=1, side="kv", turn=2)
                if expect_bypass:
                    self.assertEqual(admitted["at_ns"], ticks(2.4))
                    self.assertTrue(admitted["resident_bypass"])
                    self.assertEqual(admitted["reservation_delta_bytes"], 1)
                    self.assertIsNone(admitted["head_at_ns"])
                else:
                    self.assertGreater(admitted["at_ns"], ticks(2.4))
                    self.assertFalse(self.events("admit", job_id=1, resident_bypass=True, at_ns=ticks(2.4)))

    def test_trimmed_kv_bypasses_only_with_a_complete_reusable_prefix(self):
        trimmer = Trace("trimmer", (Round(8, 0),))
        anchor = Trace("anchor", (Round(0, 5),))
        head = Trace("head", (Round(12, 0),))
        for prefix in (7, 8):
            with self.subTest(prefix=prefix):
                warm = Trace("warm_kv", (window(8, 0, 2), Round(8, 0, prefix)), 1, 1)
                result = self.run_case(
                    profile(16), Policy("shared"), Arrival(1, warm), Arrival(2, trimmer, ticks(1)),
                    Arrival(3, anchor, ticks(2.3)), Arrival(4, head, ticks(2.5)),
                )
                admitted, = self.events("admit", job_id=1, side="kv", turn=2)
                self.assertEqual(admitted["resident_bypass"], prefix == 7)
                if prefix == 7:
                    self.assertEqual(admitted["at_ns"], ticks(2.8))
                    self.assertEqual(result.jobs[0].counts["reused_prompt_tokens"], 7)
                else:
                    self.assertGreater(admitted["at_ns"], ticks(2.8))

    def test_resident_tool_bypasses_fifo_and_avoids_restore(self):
        warm = Trace("warm_tool", (window(0, 0, 1), window(0, 1, 1)), 6, 7)
        anchor = Trace("anchor", (Round(0, 8),))
        head = Trace("head", (Round(10, 0),))
        result = self.run_case(
            profile(16), Policy("shared"), Arrival(1, warm),
            Arrival(2, anchor), Arrival(3, head, ticks(1.2)),
        )
        admitted, = self.events("admit", job_id=1, side="tool", turn=2)
        self.assertTrue(admitted["resident_bypass"])
        self.assertEqual(admitted["at_ns"], ticks(2))
        self.assertEqual(admitted["reservation_delta_bytes"], 1)
        self.assertEqual(result.jobs[0].counts["tool_restores"], 0)

    def test_resident_hit_cannot_spend_bytes_held_for_head(self):
        victim = Trace("idle_tool", (window(0, 0, 0.1), Round(0, 4)), 3, 3)
        warm = Trace("warm_kv", (window(4, 0, 2), Round(5, 0, 4)), 1, 1)
        head = Trace("head", (Round(4, 0),))
        self.run_case(
            profile(13), Policy("shared"), Arrival(1, victim),
            Arrival(2, warm), Arrival(3, head, ticks(2.2)),
        )
        reclaim, = self.events("reclaim_start", job_id=3)
        self.assertEqual(reclaim["kv_held_bytes"], 1)
        submitted, = self.events("submit", job_id=2, side="kv", turn=2)
        admitted, = self.events("admit", job_id=2, side="kv", turn=2)
        head_admit, = self.events("admit", job_id=3)
        self.assertLess(reclaim["at_ns"], submitted["at_ns"])
        self.assertLess(submitted["at_ns"], head_admit["at_ns"])
        self.assertGreaterEqual(admitted["at_ns"], head_admit["at_ns"])

    def test_replay_is_deterministic(self):
        trace = Trace("same", (window(8, 1, 3), Round(7, 2, 6)), 1, 2)
        arrivals = (Arrival(2, trace, ticks(0.25)), Arrival(1, trace))
        for name in ("shared", BELADY_ORACLE, "oracle_offline_no_prefetch"):
            with self.subTest(policy=name):
                first = self.run_case(profile(17), Policy(name), *arrivals)
                log = self.log
                second = self.run_case(profile(17), Policy(name), *arrivals)
                self.assertEqual(self.log, log)
                self.assertEqual(first, second)


class ParallelReclaimAccountingTests(unittest.TestCase):
    def make_sim(self, capacity, *traces, policy=Policy("shared")):
        self.rows = []
        sim = Simulator(profile(capacity), policy,
                        tuple(Arrival(i, trace) for i, trace in enumerate(traces, 1)), self.rows.append)
        # Start at a controlled admission boundary with explicitly resident objects.
        sim.events.clear()
        return sim

    def test_application_side_is_protected_but_other_side_can_be_reclaimed(self):
        for side, other_side in (("kv", "tool"), ("tool", "kv")):
            with self.subTest(side=side):
                owner = Trace("owner", (window(6, 0, 1, 4),), 4, 6)
                victim = Trace("victim", (Round(0, 1),), 4, 4)
                newcomer = Trace("newcomer", (Round(2, 0),))
                cold = Trace("cold", (Round(1, 0),))
                sim = self.make_sim(10, owner, victim, newcomer, cold)
                sim.set_slot(sim.jobs[0], side, "idle", 4)
                sim.set_slot(sim.jobs[0], other_side, "idle", 2)
                sim.jobs[0].slots[other_side].last_used = 1
                sim.set_slot(sim.jobs[1], "tool", "idle", 4)
                sim.submit(sim.jobs[0], side)
                sim.submit(sim.jobs[2], "kv")
                sim.submit(sim.jobs[3], "kv")
                sim.admit_requests()
                self.assertEqual(len(sim.reclaims), 2)
                self.assertEqual(sim.jobs[0].slots[side].state, "idle")
                self.assertEqual(sim.jobs[0].slots[other_side].state, "evicting")
                evictions = [row for row in self.rows if row["event"] == "evict_start"]
                self.assertEqual([(row["job_id"], row["side"]) for row in evictions],
                                 [(2, "tool"), (1, other_side)])
                self.assertFalse(sim.replay(until=ticks(0.8)))
                cold_admit, = [row for row in self.rows if row["event"] == "admit" and row["job_id"] == 4]
                self.assertEqual(cold_admit["at_ns"], ticks(0.75 if side == "kv" else 0.4))
                self.assertFalse(cold_admit["resident_bypass"])
                self.assertFalse(cold_admit.get("oracle_bypass", False))
                if side == "kv":
                    writes = [row for row in self.rows if row["event"] == "checkpoint_io_enqueue"]
                    self.assertEqual([row["start_ns"] for row in writes], [ticks(0.25), ticks(0.55)])
                    self.assertEqual([row["end_ns"] for row in writes], [ticks(0.55), ticks(0.85)])
                    self.assertEqual(len(sim.reclaims), 1)

    def test_unfundable_frontier_blocks_smaller_request_while_reclaim_is_active(self):
        owner = Trace("owner", (Round(6, 0, 4),), 2, 2)
        victim = Trace("victim", (Round(0, 1),), 4, 4)
        head = Trace("head", (Round(3, 0),))
        tail = Trace("tail", (Round(1, 0),))
        sim = self.make_sim(10, owner, victim, head, tail)
        sim.set_slot(sim.jobs[0], "kv", "idle", 4)
        sim.set_slot(sim.jobs[0], "tool", "idle", 2)
        sim.jobs[0].slots["tool"].last_used = 1
        sim.set_slot(sim.jobs[1], "tool", "idle", 4)
        for job in (sim.jobs[0], sim.jobs[2], sim.jobs[3]):
            sim.submit(job, "kv")
        sim.admit_requests()
        self.assertEqual(len(sim.reclaims), 1)
        self.assertEqual([request.job.id for request in sim.pending_requests("global")], [3, 4])
        self.assertEqual(sim.jobs[0].slots["tool"].state, "idle")
        self.assertEqual([row["job_id"] for row in self.rows if row["event"] == "queue_head"], [1, 3])
        self.assertFalse(any(row["event"] == "admit" for row in self.rows))

    def test_mixed_side_holds_are_isolated_and_natural_release_does_not_admit_early(self):
        kv = Trace("kv", (Round(4, 0),))
        tool = Trace("tool", (Round(0, 1),), 4, 4)
        requester = Trace("requester", (Round(8, 0),))
        short_tool = Trace("short_tool", (window(0, 0, 0.1),), 2, 2)
        sim = self.make_sim(14, kv, tool, kv, requester, short_tool)
        for index, side in ((0, "kv"), (1, "tool"), (2, "kv")):
            sim.set_slot(sim.jobs[index], side, "idle", 4)
            sim.jobs[index].slots[side].last_used = index
        sim.submit(sim.jobs[3], "kv")
        sim.submit(sim.jobs[4], "tool")
        sim.admit_requests()
        first, second = sim.reclaims.values()
        self.assertEqual((first.held, second.held), (2, 0))
        self.assertEqual((first.remaining, second.remaining), (2, 1))
        self.assertEqual(sim.free_bytes(), 0)
        self.assertFalse(sim.replay(until=ticks(0.25)))
        self.assertEqual((sim.held["kv"], sim.held["tool"]), (6, 0))
        self.assertEqual(sim.jobs[2].slots["kv"].resident, 2)
        self.assertEqual(first.remaining, 1)
        self.assertFalse(sim.replay(until=ticks(0.5)))
        self.assertEqual(sim.free_bytes(), 2)
        self.assertEqual(first.held + sim.free_bytes(), first.needed)
        self.assertIn(first.request.order, sim.reclaims)
        self.assertFalse(any(row["event"] == "admit" and row["job_id"] == 4 for row in self.rows))
        self.assertFalse(sim.replay(until=ticks(0.75)))
        admit, = [row for row in self.rows if row["event"] == "admit" and row["job_id"] == 4]
        self.assertEqual(admit["at_ns"], ticks(0.75))
        self.assertEqual((sim.held["kv"], sim.held["tool"]), (0, 0))
        self.assertFalse(sim.reclaims)
        self.assertEqual(sim.free_bytes(), 4)

    def test_fixed_partition_still_serializes_reclaims_on_the_same_side(self):
        victim = Trace("victim", (Round(4, 0),))
        newcomer = Trace("newcomer", (Round(2, 0),))
        sim = self.make_sim(20, victim, victim, newcomer, newcomer, policy=Policy("fixed", 50))
        sim.set_slot(sim.jobs[0], "kv", "idle", 6)
        sim.set_slot(sim.jobs[1], "kv", "idle", 4)
        for job in sim.jobs[2:]:
            sim.submit(job, "kv")
        sim.admit_requests()
        self.assertEqual(len(sim.reclaims), 1)
        self.assertEqual([row["job_id"] for row in self.rows if row["event"] == "reclaim_start"], [3])
        self.assertFalse(sim.replay(until=ticks(0.1)))
        self.assertEqual(len(sim.reclaims), 1)
        self.assertFalse(sim.replay(until=ticks(0.25)))
        starts = [row for row in self.rows if row["event"] == "reclaim_start"]
        self.assertEqual([(row["job_id"], row["at_ns"]) for row in starts], [(3, 0), (4, ticks(0.2))])


if __name__ == "__main__":
    unittest.main()
