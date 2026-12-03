"""Normalize a versioned Agent Trace dataset for the replay engine."""

from dataclasses import dataclass

from ._trace_contract import TraceData, merge_windows, read_dataset
from .config import Sources


@dataclass(frozen=True)
class ToolCall:
    name: str
    action_id: str
    start_ns: int
    end_ns: int


@dataclass(frozen=True)
class Round:
    prompt: int
    output: int
    prefix: int = 0
    tool_ns: int = 0
    tools: tuple[ToolCall, ...] = ()
    response_id: str = ""


@dataclass(frozen=True)
class Trace:
    instance: str
    rounds: tuple[Round, ...]
    tool_resident: int = 0
    tool_peak: int = 0
    historical_status: str = ""
    idle_samples: int | None = 0
    active_samples: int | None = 0
    uncovered_tools: int | None = 0
    excluded_api_calls: int = 0
    tool_memory_mode: str = "none"
    unknown_prefix_rounds: int = 0


def normalize_trace(data: TraceData) -> Trace:
    rounds = []
    for inference, calls in zip(data.rounds, data.tools):
        rounds.append(Round(
            prompt=inference.prompt,
            output=inference.output,
            prefix=inference.prefix or 0,
            tool_ns=sum(end - start for start, end in merge_windows(calls)),
            tools=tuple(ToolCall(call.name, call.call_id, call.start_ns, call.end_ns) for call in calls),
            response_id=inference.request_id,
        ))
    manifest = data.manifest
    footprint = data.footprint
    return Trace(
        instance=manifest["trace_id"],
        rounds=tuple(rounds),
        tool_resident=footprint.resident,
        tool_peak=footprint.peak,
        historical_status=manifest["historical_status"],
        idle_samples=footprint.idle_samples,
        active_samples=footprint.active_samples,
        uncovered_tools=footprint.uncovered_tools,
        excluded_api_calls=manifest.get("excluded_api_calls", 0),
        tool_memory_mode=manifest["memory"]["mode"],
        unknown_prefix_rounds=sum(inference.prefix is None for inference in data.rounds),
    )


def load_traces(sources: Sources) -> tuple[tuple[Trace, ...], dict]:
    dataset = read_dataset(sources.dataset, sources.trace_ids, sources.class_ids)
    return tuple(normalize_trace(data) for data in dataset.traces), {
        "schema_version": dataset.schema_version,
        "source_sha256": dataset.source_sha256,
        "trace_manifests": {data.manifest["trace_id"]: data.manifest for data in dataset.traces},
        "trace_class_ids": dataset.trace_class_ids,
        "trace_classes": dataset.trace_classes,
    }
