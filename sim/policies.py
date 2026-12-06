"""Policy behavior and experiment metadata, independent of the replay engine."""

from dataclasses import dataclass
from typing import Literal

Side = Literal["kv", "tool"]


@dataclass(frozen=True)
class PolicySpec:
    admission: str
    eviction: str
    global_queue: bool = True
    queues_programs: bool = False
    enforce_capacity: bool = True
    prefetch: bool = False
    baseline: bool = False


POLICY_SPECS = {
    "fixed": PolicySpec("per_side_fifo", "per_side_lru", global_queue=False, baseline=True),
    "shared": PolicySpec("global_fifo_with_resident_hits", "global_lru", baseline=True),
    "oracle_offline_no_prefetch": PolicySpec(
        "whole_trace_program_and_round_search", "whole_trace_whole_kv_or_tool", queues_programs=True,
    ),
    "oracle_offline": PolicySpec(
        "whole_trace_program_and_round_search", "whole_trace_whole_kv_or_tool_with_prefetch",
        queues_programs=True, prefetch=True,
    ),
    "relaxed": PolicySpec("global_fifo_with_resident_hits", "none", enforce_capacity=False),
}
OFFLINE_POLICIES = tuple(name for name, spec in POLICY_SPECS.items() if spec.queues_programs)
BASELINE_POLICIES = tuple(name for name, spec in POLICY_SPECS.items() if spec.baseline)


@dataclass(frozen=True)
class Policy:
    name: str
    inference_percent: int | None = None

    @property
    def spec(self) -> PolicySpec:
        try:
            return POLICY_SPECS[self.name]
        except KeyError:
            raise ValueError(f"unknown policy: {self.name}") from None

    @property
    def global_queue(self) -> bool:
        return self.spec.global_queue

    @property
    def queues_programs(self) -> bool:
        return self.spec.queues_programs

    def caps(self, dynamic_bytes: int) -> dict[Side, int] | None:
        if not self.global_queue:
            if self.inference_percent is None or not 0 < self.inference_percent < 100:
                raise ValueError("fixed policy requires an inference percentage in (0, 100)")
            kv = dynamic_bytes * self.inference_percent // 100
            return {"kv": kv, "tool": dynamic_bytes - kv}
        if self.inference_percent is not None:
            raise ValueError("only fixed policies accept an inference percentage")
        return None


def policy_matrix(inference_splits: tuple[int, ...]) -> tuple[Policy, ...]:
    return (
        *(Policy("fixed", share) for share in inference_splits),
        *(Policy(name) for name in POLICY_SPECS if name != "fixed"),
    )


@dataclass(frozen=True)
class ComparisonSpec:
    baseline: str
    oracle: str = "oracle_offline"
    ablation: str = "oracle_offline_no_prefetch"


COMPARISONS = tuple(ComparisonSpec(name) for name in BASELINE_POLICIES)
