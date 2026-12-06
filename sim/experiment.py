"""Orchestrate planned workloads, explicit oracle searches and result persistence."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

from .config import Experiment, GIB, RunConfig, resolve_config
from .engine import Simulator
from .metrics import measure_run
from .offline_experiment import Prepared, acceptance, comparison_rows, prepare, write_offline_report
from .offline_oracle import replay_candidate
from .oracle_bound import require_cp_sat
from .plan import RunPlan, WorkloadCase, build_plan
from .policies import BASELINE_POLICIES, POLICY_SPECS
from .results import ResultWriter
from .trace import load_traces


@dataclass
class CaseResult:
    runs: list[dict]
    jobs: list[dict]
    selections: list[dict]


def execute_case(case: WorkloadCase, plan: RunPlan, prepared: Prepared, writer: ResultWriter) -> CaseResult:
    profile, arrivals = case.scenario.profile, case.arrivals
    runs, jobs, selections = [], [], []
    for policy in plan.policies:
        suffix = f"fixed{policy.inference_percent}" if policy.name == "fixed" else policy.name
        case_id = f"{case.workload_id}/{suffix}"
        emit = writer.logger(case_id)
        context = {
            "case_id": case_id, "workload_id": case.workload_id, "scenario": case.scenario.name,
            "concurrency": case.concurrency, "seed": case.seed, "policy": policy.name,
            "inference_percent": policy.inference_percent,
            "dynamic_budget_bytes": profile.capacity,
        }
        emit({
            "at_ns": 0, "event": "case_start", **context,
            "total_dram_bytes": round(profile.dram_gib * GIB),
            "static_bytes": round(profile.static_gib * GIB),
            "dynamic_limit_bytes": profile.capacity if policy.spec.enforce_capacity else None,
            "side_limit_bytes": policy.caps(profile.capacity),
            "admission_policy": policy.spec.admission,
            "eviction_policy": policy.spec.eviction,
        })
        evaluations = 0
        if policy.queues_programs:
            if policy.spec.prefetch:
                candidate, evaluations = prepared.oracle, prepared.oracle_rollouts
            else:
                candidate, evaluations = prepared.no_prefetch, prepared.no_prefetch_rollouts
            simulation = replay_candidate(profile, arrivals, policy, candidate, log=emit)
            selections.append({
                "case_id": case_id, "rollouts": evaluations, "total_e2e_ns": candidate.flow,
                **asdict(candidate.schedule),
            })
        else:
            simulation = Simulator(profile, policy, arrivals, emit, measure_memory=True).run()
        run, participants = measure_run(context, simulation)
        bound = prepared.bound if policy.spec.enforce_capacity else None
        run.update(
            oracle_rollouts=evaluations,
            latency_lower_bound_ns=bound.lower_ns if bound else None,
            analytic_lower_bound_ns=bound.analytic_ns if bound else None,
            memory_lower_bound_ns=bound.memory_ns if bound else None,
            bound_status=bound.status if bound else None,
        )
        runs.append(run)
        jobs.extend(participants)
    return CaseResult(runs, jobs, selections)


def execute(plan: RunPlan, writer: ResultWriter) -> tuple[list[dict], list[dict]]:
    runs, jobs, selections = [], [], []
    workers = plan.config.execution.workers
    with ExitStack() as stack:
        executor = None
        if workers > 1:
            executor = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")))
        stack.enter_context(writer.event_stream())
        futures = [executor.submit(prepare, case.scenario.profile, case.arrivals, plan.config.oracle)
                   for case in plan.cases] if executor else []
        try:
            for index, case in enumerate(plan.cases):
                print(f"{case.workload_id} · {case.scenario.profile.dram_gib:g} GiB · "
                      f"{index + 1}/{len(plan.cases)}", file=sys.stderr, flush=True)
                prepared = (futures[index].result() if executor else
                            prepare(case.scenario.profile, case.arrivals, plan.config.oracle))
                result = execute_case(case, plan, prepared, writer)
                runs.extend(result.runs)
                jobs.extend(result.jobs)
                selections.extend(result.selections)
                writer.json("status.json", {
                    "status": "running", "cases": len(runs), "agent_replays": len(jobs),
                    "last_workload_id": case.workload_id,
                })
        finally:
            for future in futures:
                future.cancel()
    writer.json("oracle_schedules.json", selections)
    return runs, jobs


def run_experiment(
    config: RunConfig | Experiment, config_file: Path, out: Path, quick: bool = False,
) -> None:
    config = resolve_config(config)
    if config.oracle.bound == "cp-sat":
        require_cp_sat()
    traces, trace_provenance = load_traces(config.experiment.sources)
    plan = build_plan(config, traces, quick)
    out.mkdir(parents=True, exist_ok=False)
    writer = ResultWriter(out)
    try:
        writer.json("status.json", {"status": "running"})
        writer.json("sources.json", {
            **trace_provenance,
            "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        })
        writer.json("config.json", {
            "schema_version": 2, **asdict(plan.config), "quick": quick,
            "policies": {name: asdict(spec) for name, spec in POLICY_SPECS.items()},
            "profiles_by_scenario": plan.profiles(),
        })
        writer.json("traces.json", [asdict(trace) for trace in traces])
        writer.json("workloads.json", plan.workloads())
        writer.json("plan.json", plan.manifest())
        runs, jobs = execute(plan, writer)
        writer.csv("runs.csv", runs)
        writer.csv("agents.csv", jobs)
        comparisons = comparison_rows(runs)
        writer.csv("comparisons.csv", comparisons)
        summaries = {
            name: acceptance([row for row in comparisons if row["baseline_policy"] == name],
                             evaluate=plan.evaluate_acceptance, primary_scenarios=plan.primary_scenarios)
            for name in BASELINE_POLICIES
        }
        write_offline_report(out / "report.md", comparisons, summaries, plan.config.oracle)
        verdicts = {value["acceptance"] for value in summaries.values()}
        writer.json("status.json", {
            "status": "completed", "cases": len(runs), "agent_replays": len(jobs),
            "acceptance": "failed" if "failed" in verdicts else next(iter(verdicts)),
            "by_baseline": summaries,
        })
    except BaseException as error:
        writer.json("status.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
