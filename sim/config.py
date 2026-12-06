"""Configuration shared by the simulator and experiment runner."""

import os
import runpy
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path

from ._trace_contract import trace_ids

MIB = 1024 ** 2
GIB = 1024 ** 3
TICKS_PER_SECOND = 10 ** 9
DEFAULT_ROLLOUTS = 512
DEFAULT_SOLVE_S = 20.0


def ticks(seconds: float) -> int:
    return round(seconds * TICKS_PER_SECOND)


def seconds(tick_count: int) -> float:
    return tick_count / TICKS_PER_SECOND


@dataclass(frozen=True)
class Sources:
    dataset: Path
    trace_ids: tuple[str, ...] | None = None
    class_ids: tuple[str, ...] | None = None

    def validate(self) -> None:
        if self.trace_ids is not None:
            trace_ids(self.trace_ids, "sources.trace_ids")
        if self.class_ids is not None:
            trace_ids(self.class_ids, "sources.class_ids", kind="class")


@dataclass(frozen=True)
class Profile:
    dram_gib: float
    static_gib: float
    kv_bytes_per_token: int
    prefill_tps: tuple[float, ...]
    decode_tps: tuple[float, ...]
    max_batch: int
    prefill_chunk_tokens: int
    kv_evict_s: float
    tool_save_s: float
    tool_write_s: float
    tool_release_s: float
    tool_read_s: float
    tool_restore_s: float
    tool_restore_peak_mib: float
    prefix_fraction: float

    @property
    def capacity(self) -> int:
        return round(self.dram_gib * GIB) - round(self.static_gib * GIB)

    @property
    def restore_peak(self) -> int:
        return round(self.tool_restore_peak_mib * MIB)

    def validate(self) -> None:
        if not all(isfinite(x) and x >= 0 for x in (self.dram_gib, self.static_gib)):
            raise ValueError("DRAM and static memory must be finite and nonnegative")
        if self.capacity <= 0:
            raise ValueError("total DRAM must exceed static memory")
        for value in (self.kv_bytes_per_token, self.max_batch, self.prefill_chunk_tokens):
            if type(value) is not int or value < 1:
                raise ValueError("KV bytes, max batch and prefill chunk must be positive integers")
        for rates in (self.prefill_tps, self.decode_tps):
            if len(rates) < self.max_batch or any(not isfinite(x) or x <= 0 for x in rates):
                raise ValueError("each batch size needs a finite, positive rate")
        costs = (
            self.kv_evict_s, self.tool_save_s, self.tool_write_s, self.tool_release_s,
            self.tool_read_s, self.tool_restore_s, self.tool_restore_peak_mib,
        )
        if any(not isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("recovery costs and restore memory must be finite and nonnegative")
        if not 0 <= self.prefix_fraction <= 1:
            raise ValueError("prefix_fraction must be in [0, 1]")


@dataclass(frozen=True)
class Experiment:
    sources: Sources
    profile: Profile
    concurrency: tuple[int, ...]
    inference_splits: tuple[int, ...]
    seeds: tuple[int, ...]
    stagger_max_s: float
    sensitivity_concurrency: tuple[int, ...]
    sensitivity_dram_gib: tuple[float, ...]
    sensitivity_prefix_fraction: float
    sensitivity_restore_factors: tuple[float, ...]

    def validate(self) -> None:
        self.sources.validate()
        self.profile.validate()
        for field in ("concurrency", "inference_splits", "seeds", "sensitivity_concurrency"):
            values = getattr(self, field)
            if any(type(value) is not int for value in values) or len(set(values)) != len(values):
                raise ValueError(f"{field} must contain unique integers")
        if not self.concurrency or min(self.concurrency) < 1 or not self.seeds:
            raise ValueError("configure positive concurrency and at least one seed")
        if not self.inference_splits or any(not 0 < x < 100 for x in self.inference_splits):
            raise ValueError("inference_splits must contain percentages in (0, 100)")
        if any(x not in self.concurrency for x in self.sensitivity_concurrency):
            raise ValueError("sensitivity_concurrency must be a subset of concurrency")
        if not isfinite(self.stagger_max_s) or self.stagger_max_s < 0:
            raise ValueError("stagger_max_s must be finite and nonnegative")
        if not 0 <= self.sensitivity_prefix_fraction <= 1:
            raise ValueError("sensitivity_prefix_fraction must be in [0, 1]")
        for values in (self.sensitivity_dram_gib, self.sensitivity_restore_factors):
            if len(set(values)) != len(values) or any(not isfinite(x) or x <= 0 for x in values):
                raise ValueError("sensitivity values must be unique, finite and positive")


@dataclass(frozen=True)
class OracleConfig:
    rollouts: int = DEFAULT_ROLLOUTS
    bound: str = "analytic"
    solve_s: float = DEFAULT_SOLVE_S

    def validate(self) -> None:
        if type(self.rollouts) is not int or self.rollouts < 1:
            raise ValueError("oracle.rollouts must be a positive integer")
        if self.bound not in ("analytic", "cp-sat"):
            raise ValueError("oracle.bound must be analytic or cp-sat")
        if type(self.solve_s) not in (int, float) or not isfinite(self.solve_s) or self.solve_s <= 0:
            raise ValueError("oracle.solve_s must be finite and positive")


@dataclass(frozen=True)
class ExecutionConfig:
    workers: int | None = None

    def validate(self) -> None:
        if self.workers is not None and (type(self.workers) is not int or self.workers < 1):
            raise ValueError("execution.workers must be a positive integer or None (automatic)")


@dataclass(frozen=True)
class RunConfig:
    experiment: Experiment
    oracle: OracleConfig = field(default_factory=OracleConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def validate(self) -> None:
        for name, kind in (("experiment", Experiment), ("oracle", OracleConfig), ("execution", ExecutionConfig)):
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"{name} must be a {kind.__name__}")
        self.experiment.validate()
        self.oracle.validate()
        self.execution.validate()


def resolve_config(config: RunConfig | Experiment) -> RunConfig:
    """Normalize legacy inputs and resolve automatic defaults for every entry point."""
    if isinstance(config, Experiment):
        config = RunConfig(config)
    if not isinstance(config, RunConfig):
        raise ValueError("the config script must define CONFIG as a RunConfig or Experiment")
    config.validate()
    workers = config.execution.workers
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    return replace(config, execution=ExecutionConfig(workers))


def load_config(path: Path) -> RunConfig:
    return resolve_config(runpy.run_path(str(path)).get("CONFIG"))
