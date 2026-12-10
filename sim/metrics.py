"""Measure replay results independently of experiment scheduling and persistence."""

import json
from collections import Counter

from .config import seconds
from .engine import RunResult
from .report import quantile, total_flow_ns
from .trace import Trace

PHASES = (
    "kv_memory_wait", "tool_memory_wait", "gpu_wait", "prefill", "decode",
    "reprefill", "tool_restore", "tool_execute", "program_wait",
)
JOB_COUNTS = (
    "rounds_executed", "tool_calls_executed", "prefill_tokens", "decode_tokens", "first_tokens_from_prefill",
    "reused_prompt_tokens", "reprefill_tokens", "kv_evictions", "tool_evictions", "tool_restores",
    "kv_partition_blocked_requests", "tool_partition_blocked_requests", "resident_bypass_admits",
    "oracle_bypass_admits", "kv_never_used_evicted_bytes",
)
FIFO_TIMERS = ("fifo_tail_wait_ns", "fifo_head_wait_ns")
RUN_TIMERS = (
    "prefill_gpu_ns", "decode_gpu_ns", "reprefill_gpu_ns", "kv_eviction_ns",
    "tool_eviction_ns", "checkpoint_read_ns", "checkpoint_write_ns",
    "checkpoint_disk_queue_ns",
)
RUN_COUNTS = (
    "prefill_batches", "decode_batches", "max_prefill_batch", "max_decode_batch",
    "max_partition_shortfall_bytes", "tool_request_kv_evictions", "kv_request_tool_evictions",
    "max_active_programs",
)
GPU_PHASES = ("prefill", "decode", "reprefill")


def planned_work(trace: Trace) -> dict:
    return {
        "planned_rounds": len(trace.rounds),
        "planned_prompt_tokens": sum(round_.prompt for round_ in trace.rounds),
        "planned_decode_tokens": sum(round_.output for round_ in trace.rounds),
        "planned_tool_calls": sum(len(round_.tools) for round_ in trace.rounds),
        "planned_tool_ns": sum(round_.tool_ns for round_ in trace.rounds),
    }


def measure_run(context: dict, result: RunResult) -> tuple[dict, list[dict]]:
    jobs = []
    for job in result.jobs:
        trace = job.arrival.trace
        planned = planned_work(trace)
        if job.outcome == "completed":
            assert job.counts["rounds_executed"] == planned["planned_rounds"]
            assert job.counts["tool_calls_executed"] == planned["planned_tool_calls"]
            assert job.counts["decode_tokens"] == planned["planned_decode_tokens"]
            assert sum(job.counts[field] for field in (
                "prefill_tokens", "reused_prompt_tokens", "reprefill_tokens",
            )) == planned["planned_prompt_tokens"]
            assert job.times["tool_execute"] == planned["planned_tool_ns"]
        assert job.terminal_at is not None
        assert job.counts["gpu_wait_during_reprefill_ns"] <= job.times["gpu_wait"]
        if context["policy"] != "fixed":
            assert sum(job.counts[field] for field in FIFO_TIMERS) == (
                job.times["kv_memory_wait"] + job.times["tool_memory_wait"]
            )
        jobs.append({
            **context,
            "job_id": job.id,
            "instance": trace.instance,
            "historical_status": trace.historical_status,
            "arrival_ns": job.arrival.at_ns,
            "program_admitted_ns": job.program_admitted_at,
            "terminal_ns": job.terminal_at,
            "outcome": job.outcome,
            "e2e_s": seconds(job.terminal_at - job.arrival.at_ns),
            **planned,
            **{field: job.counts[field] for field in JOB_COUNTS},
            **{f"{field}_s": seconds(job.times[field]) for field in PHASES},
            **{field.removesuffix("_ns") + "_s": seconds(job.counts[field]) for field in FIFO_TIMERS},
            "gpu_wait_during_reprefill_s": seconds(job.counts["gpu_wait_during_reprefill_ns"]),
        })
    makespan = seconds(max(row["terminal_ns"] for row in jobs) - min(row["arrival_ns"] for row in jobs))
    outcomes = Counter(row["outcome"] for row in jobs)
    completed = [row["e2e_s"] for row in jobs if row["outcome"] == "completed"]
    counts = dict(sorted((key, value) for key, value in outcomes.items() if key != "completed"))
    run = {
        **context,
        "submitted": len(jobs),
        "completed": len(completed),
        "completion_rate": len(completed) / len(jobs),
        "makespan_s": makespan,
        "drained_at_s": seconds(result.drained_at_ns),
        "goodput_per_min": 60 * len(completed) / makespan if makespan else None,
        "e2e_p50_s": quantile(completed, 0.5),
        "e2e_p95_s": quantile(completed, 0.95),
        "failure_reasons": json.dumps(counts, sort_keys=True),
        **{field: sum(row[field] for row in jobs) for field in planned_work(result.jobs[0].arrival.trace)},
        **{field: sum(row[field] for row in jobs) for field in JOB_COUNTS},
        **{f"{field}_s": sum(row[f"{field}_s"] for row in jobs) for field in PHASES},
        **{field: sum(row[field] for row in jobs)
           for field in ("fifo_head_wait_s", "fifo_tail_wait_s")},
        "gpu_wait_during_reprefill_s": sum(row["gpu_wait_during_reprefill_s"] for row in jobs),
        **{field.removesuffix("_ns") + "_s": seconds(result.counters.get(field, 0)) for field in RUN_TIMERS},
        **{field: result.counters.get(field, 0) for field in RUN_COUNTS},
        **result.peaks,
        "kv_never_used_byte_ns": result.counters.get("kv_never_used_byte_ns", 0),
        "total_e2e_ns": total_flow_ns(result),
    }
    budget_time = context["dynamic_budget_bytes"] * result.drained_at_ns
    for metric in ("resident", "active", "productive"):
        byte_ns = result.counters.get(f"{metric}_byte_ns", 0)
        run[f"{metric}_byte_ns"] = byte_ns
        run[f"mean_{metric}_utilization"] = byte_ns / budget_time if budget_time else None
    gpu_ns = sum(result.counters.get(f"{phase}_gpu_ns", 0) for phase in GPU_PHASES)
    extrapolated_ns = 0
    for phase in GPU_PHASES:
        ns = result.counters.get(f"{phase}_extrapolated_gpu_ns", 0)
        extrapolated_ns += ns
        run[f"{phase}_extrapolated_batches"] = result.counters.get(f"{phase}_extrapolated_batches", 0)
        run[f"{phase}_extrapolated_gpu_s"] = seconds(ns)
        phase_ns = result.counters.get(f"{phase}_gpu_ns", 0)
        run[f"{phase}_extrapolated_fraction"] = ns / phase_ns if phase_ns else 0.0
    run["extrapolated_gpu_fraction"] = extrapolated_ns / gpu_ns if gpu_ns else 0.0
    return run, jobs


