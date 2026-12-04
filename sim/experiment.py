"""Run paired sweeps and save the replay inputs and results."""

import csv
import gzip
import hashlib
import io
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

from .config import Experiment, GIB, Profile, oracle_window_ticks, seconds, ticks
from .engine import OFFLINE_POLICIES, Arrival, Policy, RunResult, Simulator
from .offline_experiment import OfflineOptions, acceptance, comparison_rows, prepare, write_offline_report
from .offline_oracle import replay_candidate, total_flow_ns
from .oracle_bound import require_cp_sat
from .report import BASELINE_POLICIES, build_comparisons, quantile, write_report
from .trace import Trace, load_traces

PHASES = (
    "kv_memory_wait", "tool_memory_wait", "gpu_wait", "prefill", "decode",
    "reprefill", "tool_restore", "tool_execute",
)
JOB_COUNTS = (
    "rounds_executed", "tool_calls_executed", "prefill_tokens", "decode_tokens",
    "reused_prompt_tokens", "reprefill_tokens", "kv_evictions", "tool_evictions", "tool_restores",
    "kv_partition_blocked_requests", "tool_partition_blocked_requests", "resident_bypass_admits",
    "oracle_bypass_admits",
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
)
OFFLINE_RUN_TIMERS = ("kv_prefetch_gpu_ns", "kv_prefetch_elapsed_ns", "tool_prefetch_elapsed_ns")
OFFLINE_RUN_COUNTS = (
    "max_active_programs", "kv_prefetches", "tool_prefetches", "kv_prefetch_hits", "tool_prefetch_hits",
    "kv_prefetch_tokens", "kv_prefetch_unused", "kv_prefetch_unused_tokens", "tool_prefetch_unused",
)
POLICY_ADMISSION = {
    "fixed": "per_side_fifo",
    "shared": "global_fifo_with_resident_hits",
    "oracle_fifo": "global_fifo_with_resident_hits",
    "oracle": "bounded_lookahead_queue_reordering",
    "relaxed": "global_fifo_with_resident_hits",
    "oracle_offline_no_prefetch": "whole_trace_program_and_round_search",
    "oracle_offline": "whole_trace_program_and_round_search",
}
POLICY_EVICTION = {
    "fixed": "per_side_lru",
    "shared": "global_lru",
    "oracle_fifo": "bounded_lookahead_wait_or_reclaim",
    "oracle": "bounded_lookahead_wait_or_reclaim",
    "relaxed": "none",
    "oracle_offline_no_prefetch": "whole_trace_whole_kv_or_tool",
    "oracle_offline": "whole_trace_whole_kv_or_tool_with_prefetch",
}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def arrivals_for(
    traces: tuple[Trace, ...], concurrency: int, seed: int, stagger_max_s: float
) -> tuple[Arrival, ...]:
    rng = random.Random(seed)
    start_times = [ticks(rng.uniform(0, stagger_max_s)) for _ in range(concurrency)]
    first = min(start_times)
    return tuple(
        Arrival(index + 1, traces[(index + seed) % len(traces)], start - first)
        for index, start in enumerate(start_times)
    )


def scenarios(config: Experiment, quick: bool) -> list[tuple[str, Profile, tuple[int, ...], float]]:
    main = ("burst", config.profile, config.concurrency, 0.0)
    if quick:
        return [main]
    result = [main, ("staggered", config.profile, config.concurrency, config.stagger_max_s)]
    subset = config.sensitivity_concurrency
    if not subset:
        return result
    for capacity in config.sensitivity_dram_gib:
        result.append((f"dram_{capacity:g}gib", replace(config.profile, dram_gib=capacity), subset, 0.0))
    result.append((
        "prefix_sensitivity", replace(config.profile, prefix_fraction=config.sensitivity_prefix_fraction),
        subset, 0.0,
    ))
    for factor in config.sensitivity_restore_factors:
        adjusted = replace(
            config.profile, tool_read_s=config.profile.tool_read_s * factor,
            tool_restore_s=config.profile.tool_restore_s * factor,
        )
        result.append((f"restore_{factor:g}x", adjusted, subset, 0.0))
    return result


def planned_work(trace: Trace) -> dict:
    return {
        "planned_rounds": len(trace.rounds),
        "planned_prompt_tokens": sum(round_.prompt for round_ in trace.rounds),
        "planned_decode_tokens": sum(round_.output for round_ in trace.rounds),
        "planned_tool_calls": sum(len(round_.tools) for round_ in trace.rounds),
        "planned_tool_ns": sum(round_.tool_ns for round_ in trace.rounds),
    }


def measure_run(context: dict, result: RunResult, *, offline: bool = False) -> tuple[dict, list[dict]]:
    phases = (*PHASES, "program_wait") if offline else PHASES
    timers = (*RUN_TIMERS, *OFFLINE_RUN_TIMERS) if offline else RUN_TIMERS
    counters = (*RUN_COUNTS, *OFFLINE_RUN_COUNTS) if offline else RUN_COUNTS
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
        if context.get("policy") in ("shared", "oracle_fifo", "oracle", "relaxed", *OFFLINE_POLICIES):
            assert sum(job.counts[field] for field in FIFO_TIMERS) == (
                job.times["kv_memory_wait"] + job.times["tool_memory_wait"]
            )
        jobs.append({
            **context,
            "job_id": job.id,
            "instance": trace.instance,
            "historical_status": trace.historical_status,
            "arrival_ns": job.arrival.at_ns,
            **({"program_admitted_ns": job.program_admitted_at} if offline else {}),
            "terminal_ns": job.terminal_at,
            "outcome": job.outcome,
            "e2e_s": seconds(job.terminal_at - job.arrival.at_ns),
            **planned,
            **{field: job.counts[field] for field in JOB_COUNTS},
            **{f"{field}_s": seconds(job.times[field]) for field in phases},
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
        **{f"{field}_s": sum(row[f"{field}_s"] for row in jobs) for field in phases},
        **{field: sum(row[field] for row in jobs)
           for field in ("fifo_head_wait_s", "fifo_tail_wait_s")},
        "gpu_wait_during_reprefill_s": sum(row["gpu_wait_during_reprefill_s"] for row in jobs),
        **{field.removesuffix("_ns") + "_s": seconds(result.counters.get(field, 0)) for field in timers},
        **{field: result.counters.get(field, 0) for field in counters},
        **result.peaks,
    }
    if offline:
        run["total_e2e_ns"] = total_flow_ns(result)
        budget_time = context["dynamic_budget_bytes"] * result.drained_at_ns
        for metric in ("resident", "active", "productive"):
            byte_ns = result.counters.get(f"{metric}_byte_ns", 0)
            run[f"{metric}_byte_ns"] = byte_ns
            run[f"mean_{metric}_utilization"] = byte_ns / budget_time if budget_time else None
    return run, jobs


def execute(
    config: Experiment, traces: tuple[Trace, ...], out: Path, quick: bool,
    offline: OfflineOptions | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict[str, dict]]:
    policies = [Policy("fixed", share) for share in config.inference_splits]
    policies.append(Policy("shared"))
    if offline is None:
        policies.extend((
            Policy("oracle_fifo", oracle_window_s=config.oracle_window_s),
            Policy("oracle", oracle_window_s=config.oracle_window_s),
            Policy("relaxed"),
        ))
    else:
        policies.extend(Policy(name) for name in OFFLINE_POLICIES)
    seeds = config.seeds[:1] if quick else config.seeds
    runs, jobs, workloads, profiles = [], [], [], {}
    selections = []
    cases = []
    for scenario, profile, levels, stagger in scenarios(config, quick):
        profiles[scenario] = {**asdict(profile), "stagger_max_s": stagger}
        for concurrency in levels:
            for seed in seeds:
                workload_id = f"{scenario}/n{concurrency}/seed{seed}"
                arrivals = arrivals_for(traces, concurrency, seed, stagger)
                cases.append((workload_id, scenario, concurrency, seed, profile, arrivals))
                workloads.append({
                    "workload_id": workload_id,
                    "arrivals": [
                        {"job_id": arrival.job_id, "instance": arrival.trace.instance, "arrival_ns": arrival.at_ns}
                        for arrival in arrivals
                    ],
                })

    with ExitStack() as stack:
        executor = None
        if offline is not None and offline.workers > 1:
            executor = stack.enter_context(ProcessPoolExecutor(
                max_workers=min(offline.workers, len(cases)), mp_context=get_context("spawn"),
            ))
        futures = [executor.submit(prepare, case[-2], case[-1], offline) for case in cases] if executor else []
        file = stack.enter_context((out / "events.jsonl.gz").open("wb"))
        compressed = stack.enter_context(gzip.GzipFile(fileobj=file, filename="", mode="wb", compresslevel=3, mtime=0))
        events = stack.enter_context(io.TextIOWrapper(compressed, encoding="utf-8"))

        def emit(row: dict) -> None:
            row["case_id"] = case_id
            events.write(json.dumps(row, separators=(",", ":")) + "\n")

        for index, (workload_id, scenario, concurrency, seed, profile, arrivals) in enumerate(cases):
            print(f"{workload_id} · {profile.dram_gib:g} GiB · {index + 1}/{len(cases)}", file=sys.stderr, flush=True)
            prepared = None
            if offline is not None:
                prepared = futures[index].result() if executor else prepare(profile, arrivals, offline)
            for policy in policies:
                suffix = f"fixed{policy.inference_percent}" if policy.name == "fixed" else policy.name
                case_id = f"{workload_id}/{suffix}"
                context = {
                    "case_id": case_id, "workload_id": workload_id, "scenario": scenario,
                    "concurrency": concurrency, "seed": seed, "policy": policy.name,
                    "inference_percent": policy.inference_percent,
                }
                if prepared is not None:
                    context["dynamic_budget_bytes"] = profile.capacity
                emit({
                    "at_ns": 0, "event": "case_start", **context,
                    "total_dram_bytes": round(profile.dram_gib * GIB),
                    "static_bytes": round(profile.static_gib * GIB),
                    "dynamic_limit_bytes": None if policy.name == "relaxed" else profile.capacity,
                    "side_limit_bytes": policy.caps(profile.capacity),
                    "admission_policy": POLICY_ADMISSION[policy.name],
                    "eviction_policy": POLICY_EVICTION[policy.name],
                    **({"oracle_window_ns": oracle_window_ticks(policy.oracle_window_s)}
                       if policy.uses_oracle else {}),
                })
                evaluations = 0
                if prepared is not None and policy.name in OFFLINE_POLICIES:
                    if policy.name == "oracle_offline_no_prefetch":
                        candidate, evaluations = prepared.no_prefetch, prepared.no_prefetch_rollouts
                    else:
                        candidate, evaluations = prepared.oracle, prepared.oracle_rollouts
                    simulation = replay_candidate(profile, arrivals, policy, candidate, log=emit)
                    selections.append({
                        "case_id": case_id, "rollouts": evaluations, "total_e2e_ns": candidate.flow,
                        **asdict(candidate.schedule),
                    })
                else:
                    simulation = Simulator(profile, policy, arrivals, emit, measure_memory=prepared is not None).run()
                run, participants = measure_run(context, simulation, offline=prepared is not None)
                if prepared is not None:
                    run.update(
                        oracle_rollouts=evaluations,
                        latency_lower_bound_ns=prepared.bound.lower_ns,
                        analytic_lower_bound_ns=prepared.bound.analytic_ns,
                        memory_lower_bound_ns=prepared.bound.memory_ns,
                        bound_status=prepared.bound.status,
                    )
                runs.append(run)
                jobs.extend(participants)
            if prepared is not None:
                write_json(out / "status.json", {
                    "status": "running", "cases": len(runs), "agent_replays": len(jobs),
                    "last_workload_id": workload_id,
                })
    if offline is not None:
        write_json(out / "oracle_schedules.json", selections)
    return runs, jobs, workloads, profiles


def run_experiment(
    config: Experiment, config_file: Path, out: Path, quick: bool = False,
    *, offline: OfflineOptions | None = None,
) -> None:
    config.validate()
    if offline is not None:
        offline.validate()
        if offline.bound == "cp-sat":
            require_cp_sat()
    for _, profile, _, _ in scenarios(config, quick):
        profile.validate()
    traces, trace_provenance = load_traces(config.sources)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "status.json", {"status": "running"})
    try:
        write_json(out / "sources.json", {
            **trace_provenance,
            "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        })
        run_config = {
            "experiment": asdict(config), "quick": quick,
            "policies": {name: {"admission": admission, "eviction": POLICY_EVICTION[name]}
                         for name, admission in POLICY_ADMISSION.items()
                         if name in BASELINE_POLICIES or (name in OFFLINE_POLICIES) == (offline is not None)},
        }
        if offline is not None:
            run_config["offline_oracle"] = asdict(offline)
        write_json(out / "config.json", run_config)
        write_json(out / "traces.json", [asdict(trace) for trace in traces])
        runs, jobs, workloads, profiles = execute(config, traces, out, quick, offline)
        write_json(out / "workloads.json", workloads)
        write_json(out / "config.json", {**run_config, "profiles_by_scenario": profiles})
        write_csv(out / "runs.csv", runs)
        write_csv(out / "agents.csv", jobs)
        comparisons = comparison_rows(runs) if offline is not None else build_comparisons(runs, jobs)
        write_csv(out / "comparisons.csv", comparisons)
        summary = {}
        if offline is not None:
            summaries = {
                name: acceptance([row for row in comparisons if row["baseline_policy"] == name], quick)
                for name in BASELINE_POLICIES
            }
            write_offline_report(out / "report.md", comparisons, summaries, offline)
            verdicts = {value["acceptance"] for value in summaries.values()}
            summary = {
                "acceptance": "failed" if "failed" in verdicts else next(iter(verdicts)),
                "by_baseline": summaries,
            }
        else:
            write_report(out / "report.md", config, traces, comparisons, len(runs), quick)
        write_json(out / "status.json", {
            "status": "completed", "cases": len(runs), "agent_replays": len(jobs), **summary,
        })
    except BaseException as error:
        write_json(out / "status.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
