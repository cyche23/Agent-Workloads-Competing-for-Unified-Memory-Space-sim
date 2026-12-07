"""Expand concurrency and seed combinations into a deterministic mixed run plan."""

from dataclasses import asdict, dataclass, replace
from typing import Literal

from .config import ExecutionConfig, Experiment, RunConfig, WorkloadConfig, resolve_config
from .engine import Arrival
from .policies import Policy, policy_matrix
from .sampling import Sampling, resolve_sampling
from .trace import Trace


@dataclass(frozen=True)
class WorkloadCase:
    concurrency: int
    seed: int
    arrivals: tuple[Arrival, ...]
    job_groups: tuple[str, ...]
    group_counts: dict[str, int]

    @property
    def workload_id(self) -> str:
        return f"burst/n{self.concurrency}/seed{self.seed}"


@dataclass(frozen=True)
class RunPlan:
    config: RunConfig
    mode: Literal["quick", "full"]
    cases: tuple[WorkloadCase, ...]
    policies: tuple[Policy, ...]
    sampling: Sampling

    @property
    def evaluate_acceptance(self) -> bool:
        return self.mode == "full"

    def workloads(self) -> list[dict]:
        return [{
            "workload_id": case.workload_id,
            "workload_name": self.sampling.workload.name,
            "workload_fingerprint": self.sampling.fingerprint,
            "concurrency": case.concurrency, "seed": case.seed,
            "group_counts": case.group_counts,
            "arrivals": [
                {"job_id": arrival.job_id, "instance": arrival.trace.instance, "arrival_ns": arrival.at_ns,
                 "group": group, "class_id": self.sampling.class_ids.get(arrival.trace.instance)}
                for arrival, group in zip(case.arrivals, case.job_groups)
            ],
        } for case in self.cases]

    def manifest(self) -> dict:
        return {
            "schema_version": 3,
            "mode": self.mode,
            "evaluate_acceptance": self.evaluate_acceptance,
            "scenario": "burst",
            "sampling": self.sampling.summary(),
            "group_counts_by_concurrency": {str(case.concurrency): case.group_counts for case in self.cases},
            "workers": self.config.execution.workers,
            "workloads": len(self.cases),
            "final_replays": len(self.cases) * len(self.policies),
            "max_search_rollouts": (
                len(self.cases) * sum(policy.queues_programs for policy in self.policies) * self.config.oracle.rollouts
            ),
            "policies": [asdict(policy) for policy in self.policies],
            "workload_ids": [case.workload_id for case in self.cases],
        }


def build_plan(
    config: RunConfig | Experiment, traces: tuple[Trace, ...], quick: bool = False, *,
    workload: WorkloadConfig, provenance: dict | None = None,
) -> RunPlan:
    config = resolve_config(config)
    if not traces:
        raise ValueError("a run plan requires at least one trace")
    sampling = resolve_sampling(workload, traces, provenance or {})
    experiment = config.experiment
    seeds = experiment.seeds[:1] if quick else experiment.seeds
    cases = []
    for concurrency in experiment.concurrency:
        counts = dict(zip((group.name for group in workload.groups), sampling.quotas(concurrency)))
        for seed in seeds:
            arrivals, groups = sampling.sample(concurrency, seed)
            cases.append(WorkloadCase(concurrency, seed, arrivals, groups, counts))
    config = replace(config, execution=ExecutionConfig(min(config.execution.workers, len(cases))))
    return RunPlan(config, "quick" if quick else "full", tuple(cases),
                   policy_matrix(experiment.inference_splits), sampling)
