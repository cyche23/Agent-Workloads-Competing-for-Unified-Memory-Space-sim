"""Expand burst concurrency and seed combinations into a deterministic run plan."""

from dataclasses import asdict, dataclass, replace
from typing import Literal

from .config import ExecutionConfig, Experiment, RunConfig, resolve_config
from .engine import Arrival
from .policies import Policy, policy_matrix
from .trace import Trace


@dataclass(frozen=True)
class WorkloadCase:
    concurrency: int
    seed: int
    arrivals: tuple[Arrival, ...]

    @property
    def workload_id(self) -> str:
        return f"burst/n{self.concurrency}/seed{self.seed}"


@dataclass(frozen=True)
class RunPlan:
    config: RunConfig
    mode: Literal["quick", "full"]
    cases: tuple[WorkloadCase, ...]
    policies: tuple[Policy, ...]

    @property
    def evaluate_acceptance(self) -> bool:
        return self.mode == "full"

    def workloads(self) -> list[dict]:
        return [{
            "workload_id": case.workload_id,
            "arrivals": [
                {"job_id": arrival.job_id, "instance": arrival.trace.instance, "arrival_ns": arrival.at_ns}
                for arrival in case.arrivals
            ],
        } for case in self.cases]

    def manifest(self) -> dict:
        return {
            "schema_version": 2,
            "mode": self.mode,
            "evaluate_acceptance": self.evaluate_acceptance,
            "scenario": "burst",
            "workers": self.config.execution.workers,
            "workloads": len(self.cases),
            "final_replays": len(self.cases) * len(self.policies),
            "max_search_rollouts": (
                len(self.cases) * sum(policy.queues_programs for policy in self.policies) * self.config.oracle.rollouts
            ),
            "policies": [asdict(policy) for policy in self.policies],
            "workload_ids": [case.workload_id for case in self.cases],
        }


def arrivals_for(
    traces: tuple[Trace, ...], concurrency: int, seed: int,
) -> tuple[Arrival, ...]:
    return tuple(
        Arrival(index + 1, traces[(index + seed) % len(traces)])
        for index in range(concurrency)
    )


def build_plan(config: RunConfig | Experiment, traces: tuple[Trace, ...], quick: bool = False) -> RunPlan:
    config = resolve_config(config)
    if not traces:
        raise ValueError("a run plan requires at least one trace")
    experiment = config.experiment
    seeds = experiment.seeds[:1] if quick else experiment.seeds
    cases = tuple(
        WorkloadCase(concurrency, seed, arrivals_for(traces, concurrency, seed))
        for concurrency in experiment.concurrency for seed in seeds
    )
    config = replace(config, execution=ExecutionConfig(min(config.execution.workers, len(cases))))
    return RunPlan(config, "quick" if quick else "full", cases, policy_matrix(experiment.inference_splits))
