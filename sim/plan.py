"""Expand validated configuration into a deterministic, inspectable run plan."""

import random
from dataclasses import asdict, dataclass, replace
from typing import Literal

from .config import ExecutionConfig, Experiment, Profile, RunConfig, resolve_config, ticks
from .engine import Arrival
from .policies import Policy, policy_matrix
from .trace import Trace


@dataclass(frozen=True)
class Scenario:
    name: str
    profile: Profile
    concurrency: tuple[int, ...]
    stagger_max_s: float = 0.0
    primary: bool = False


@dataclass(frozen=True)
class WorkloadCase:
    scenario: Scenario
    concurrency: int
    seed: int
    arrivals: tuple[Arrival, ...]

    @property
    def workload_id(self) -> str:
        return f"{self.scenario.name}/n{self.concurrency}/seed{self.seed}"


@dataclass(frozen=True)
class RunPlan:
    config: RunConfig
    mode: Literal["quick", "full"]
    scenarios: tuple[Scenario, ...]
    cases: tuple[WorkloadCase, ...]
    policies: tuple[Policy, ...]

    @property
    def evaluate_acceptance(self) -> bool:
        return self.mode == "full"

    @property
    def primary_scenarios(self) -> tuple[str, ...]:
        return tuple(scenario.name for scenario in self.scenarios if scenario.primary)

    def workloads(self) -> list[dict]:
        return [{
            "workload_id": case.workload_id,
            "arrivals": [
                {"job_id": arrival.job_id, "instance": arrival.trace.instance, "arrival_ns": arrival.at_ns}
                for arrival in case.arrivals
            ],
        } for case in self.cases]

    def profiles(self) -> dict[str, dict]:
        return {scenario.name: {**asdict(scenario.profile), "stagger_max_s": scenario.stagger_max_s}
                for scenario in self.scenarios}

    def manifest(self) -> dict:
        return {
            "schema_version": 1,
            "mode": self.mode,
            "evaluate_acceptance": self.evaluate_acceptance,
            "primary_scenarios": self.primary_scenarios,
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
    traces: tuple[Trace, ...], concurrency: int, seed: int, stagger_max_s: float,
) -> tuple[Arrival, ...]:
    rng = random.Random(seed)
    start_times = [ticks(rng.uniform(0, stagger_max_s)) for _ in range(concurrency)]
    first = min(start_times)
    return tuple(
        Arrival(index + 1, traces[(index + seed) % len(traces)], start - first)
        for index, start in enumerate(start_times)
    )


def scenarios(config: Experiment, quick: bool) -> tuple[Scenario, ...]:
    result = [Scenario("burst", config.profile, config.concurrency, primary=True)]
    if quick:
        return tuple(result)
    result.append(Scenario("staggered", config.profile, config.concurrency, config.stagger_max_s, primary=True))
    subset = config.sensitivity_concurrency
    if not subset:
        return tuple(result)
    for capacity in config.sensitivity_dram_gib:
        result.append(Scenario(f"dram_{capacity:g}gib", replace(config.profile, dram_gib=capacity), subset))
    result.append(Scenario(
        "prefix_sensitivity", replace(config.profile, prefix_fraction=config.sensitivity_prefix_fraction), subset,
    ))
    for factor in config.sensitivity_restore_factors:
        adjusted = replace(
            config.profile, tool_read_s=config.profile.tool_read_s * factor,
            tool_restore_s=config.profile.tool_restore_s * factor,
        )
        result.append(Scenario(f"restore_{factor:g}x", adjusted, subset))
    return tuple(result)


def build_plan(config: RunConfig | Experiment, traces: tuple[Trace, ...], quick: bool = False) -> RunPlan:
    config = resolve_config(config)
    if not traces:
        raise ValueError("a run plan requires at least one trace")
    experiment = config.experiment
    selected = scenarios(experiment, quick)
    for scenario in selected:
        scenario.profile.validate()
    if len({scenario.name for scenario in selected}) != len(selected):
        raise ValueError("scenario names must be unique")
    seeds = experiment.seeds[:1] if quick else experiment.seeds
    cases = tuple(
        WorkloadCase(scenario, concurrency, seed,
                     arrivals_for(traces, concurrency, seed, scenario.stagger_max_s))
        for scenario in selected for concurrency in scenario.concurrency for seed in seeds
    )
    config = replace(config, execution=ExecutionConfig(min(config.execution.workers, len(cases))))
    return RunPlan(config, "quick" if quick else "full", selected, cases, policy_matrix(experiment.inference_splits))
