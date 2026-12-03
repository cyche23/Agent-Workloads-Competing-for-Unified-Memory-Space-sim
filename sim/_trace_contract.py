"""Agent Trace reader and validator shared with the simulator."""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 2
TRACE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
CLASS_LABELS = ("tool_environment_id", "agent_harness_id")
CLASS_FIELDS = (*CLASS_LABELS, "model", "tokenizer")
STATUSES = ("finished", "historical_error", "timeout", "cancelled", "unknown")
PREFIX_SOURCES = ("token_match", "provider_cache_proxy", "unavailable")


@dataclass(frozen=True)
class Inference:
    request_id: str
    prompt: int
    output: int
    prefix: int | None
    start_ns: int | None
    end_ns: int | None


@dataclass(frozen=True)
class ToolCall:
    request_id: str
    call_id: str
    name: str
    start_ns: int
    end_ns: int


@dataclass(frozen=True)
class Footprint:
    resident: int
    peak: int
    idle_samples: int | None
    active_samples: int | None
    uncovered_tools: int | None


@dataclass(frozen=True)
class TraceData:
    manifest: dict
    rounds: tuple[Inference, ...]
    tools: tuple[tuple[ToolCall, ...], ...]
    footprint: Footprint


@dataclass(frozen=True)
class Dataset:
    schema_version: int
    traces: tuple[TraceData, ...]
    source_sha256: dict[str, str]
    trace_class_ids: dict[str, str] = field(default_factory=dict)
    trace_classes: dict[str, dict] = field(default_factory=dict)


def object_fields(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    missing = set(required).difference(value)
    extra = set(value).difference(required, optional)
    if missing or extra:
        raise ValueError(f"{path}: missing fields {sorted(missing)}, unexpected fields {sorted(extra)}")
    return value


def text(value, location):
    if not isinstance(value, str) or not value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError(f"{location}: expected a nonempty string without control characters")
    return value


def integer(value, location):
    if type(value) is not int or value < 0:
        raise ValueError(f"{location}: expected a nonnegative integer")
    return value


def choice(value, choices, location):
    if value not in choices:
        raise ValueError(f"{location}: expected one of {', '.join(choices)}")
    return value


def trace_id(value, location):
    if not isinstance(value, str) or TRACE_ID.fullmatch(value) is None:
        raise ValueError(f"{location}: invalid trace ID {value!r}")
    return value


def trace_ids(values, location, *, kind="trace"):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{location}: expected a nonempty list of {kind} IDs")
    ids = tuple(trace_id(value, location) for value in values)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{location}: duplicate {kind} IDs")
    return ids


def decode_object(data, location):
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as error:
        raise ValueError(f"{location}: {error}") from error


def read_json(path: Path, hashes: dict):
    data = path.read_bytes()
    hashes[str(path.absolute())] = hashlib.sha256(data).hexdigest()
    return decode_object(data, path)


def read_lines(path: Path, hashes: dict):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            location = f"{path}:{line_number}"
            yield decode_object(line, location), location
    hashes[str(path.absolute())] = digest.hexdigest()


def read_manifest(path: Path, expected_id: str | None, hashes: dict) -> dict:
    manifest = object_fields(read_json(path, hashes), path, (
        "trace_id", "historical_status", "framework", "environment", "model",
        "token_count_source", "prefix_source", "exporter_version", "source", "memory",
    ), ("tokenizer", "excluded_api_calls", "legacy_source_sha256", *CLASS_LABELS))
    actual_id = trace_id(manifest["trace_id"], f"{path}: trace_id")
    if expected_id is not None and actual_id != expected_id:
        raise ValueError(f"{path}: trace ID {actual_id!r} differs from dataset ID {expected_id!r}")
    for field in ("framework", "environment", "model", "exporter_version", "source"):
        text(manifest[field], f"{path}: {field}")
    choice(manifest["historical_status"], STATUSES, f"{path}: historical_status")
    token_source = choice(manifest["token_count_source"], ("api_usage", "tokenizer"), f"{path}: token_count_source")
    choice(manifest["prefix_source"], PREFIX_SOURCES, f"{path}: prefix_source")
    if token_source == "tokenizer" or "tokenizer" in manifest:
        text(manifest.get("tokenizer"), f"{path}: tokenizer")
    if any(label in manifest for label in CLASS_LABELS):
        class_identity(manifest, path)
    integer(manifest.get("excluded_api_calls", 0), f"{path}: excluded_api_calls")
    if "legacy_source_sha256" in manifest:
        digests = manifest["legacy_source_sha256"]
        if not isinstance(digests, dict) or not digests:
            raise ValueError(f"{path}: legacy_source_sha256 must be an object of source names and SHA-256 digests")
        for name, digest in digests.items():
            if not name or not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
                raise ValueError(f"{path}: invalid legacy source digest for {name!r}")
    return manifest


def class_identity(manifest: dict, location) -> dict:
    identity = {label: trace_id(manifest.get(label), f"{location}: {label}") for label in CLASS_LABELS}
    identity["model"] = text(manifest.get("model"), f"{location}: model")
    tokenizer = manifest.get("tokenizer")
    identity["tokenizer"] = None if tokenizer is None else text(tokenizer, f"{location}: tokenizer")
    return identity


def json_sha256(value) -> str:
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def class_id_for(identity: dict) -> str:
    labels = [identity[label][:32] for label in CLASS_LABELS]
    return "--".join((*labels, json_sha256(identity)))


def validate_prefix(prefix, turn: int, prompt: int, previous_context: int, source: str, location: str) -> None:
    if prefix is not None:
        integer(prefix, f"{location}: prefix_tokens")
        if prefix > min(previous_context, prompt):
            raise ValueError(f"{location}: prefix_tokens exceeds the reusable context")
    if turn == 1 and prefix != 0:
        raise ValueError(f"{location}: first turn prefix_tokens must be 0")
    if source == "unavailable" and prefix:
        raise ValueError(f"{location}: positive prefix_tokens requires a measured prefix source")


def read_inference(path: Path, prefix_source: str, hashes: dict) -> dict[str, Inference]:
    rounds = {}
    previous_context = 0
    for turn, (value, location) in enumerate(read_lines(path, hashes), 1):
        row = object_fields(value, location, (
            "turn", "request_id", "prompt_tokens", "output_tokens", "prefix_tokens",
        ), ("start_ns", "end_ns"))
        if integer(row["turn"], f"{location}: turn") != turn:
            raise ValueError(f"{location}: expected turn {turn}")
        request = text(row["request_id"], f"{location}: request_id")
        if request in rounds:
            raise ValueError(f"{location}: duplicate request ID {request!r}")
        prompt = integer(row["prompt_tokens"], f"{location}: prompt_tokens")
        output = integer(row["output_tokens"], f"{location}: output_tokens")
        prefix = row["prefix_tokens"]
        validate_prefix(prefix, turn, prompt, previous_context, prefix_source, location)
        start = end = None
        if "start_ns" in row or "end_ns" in row:
            start = integer(row.get("start_ns"), f"{location}: start_ns")
            end = integer(row.get("end_ns"), f"{location}: end_ns")
            if end < start:
                raise ValueError(f"{location}: inference ends before it starts")
        rounds[request] = Inference(request, prompt, output, prefix, start, end)
        previous_context = prompt + output
    if not rounds:
        raise ValueError(f"{path}: expected at least one inference round")
    return rounds


def read_tools(path: Path, rounds: dict[str, Inference], hashes: dict) -> tuple[tuple[ToolCall, ...], ...]:
    calls_by_round: dict[str, list[ToolCall]] = {key: [] for key in rounds}
    calls = set()
    for value, location in read_lines(path, hashes):
        row = object_fields(value, location, ("request_id", "call_id", "name", "start_ns", "end_ns"))
        request = text(row["request_id"], f"{location}: request_id")
        call_id = text(row["call_id"], f"{location}: call_id")
        if request not in rounds:
            raise ValueError(f"{location}: tool {call_id!r} references unknown request {request!r}")
        if call_id in calls:
            raise ValueError(f"{location}: duplicate tool call ID {call_id!r}")
        calls.add(call_id)
        name = text(row["name"], f"{location}: name")
        start = integer(row["start_ns"], f"{location}: start_ns")
        end = integer(row["end_ns"], f"{location}: end_ns")
        if end < start:
            raise ValueError(f"{location}: tool {call_id!r} ends before it starts")
        calls_by_round[request].append(ToolCall(request, call_id, name, start, end))

    previous_end = 0
    for request, calls in calls_by_round.items():
        inference = rounds[request]
        if inference.start_ns is not None:
            if inference.start_ns < previous_end:
                raise ValueError(f"{path.parent}: inference {request!r} overlaps an earlier round")
            previous_end = inference.end_ns
        calls.sort(key=lambda call: call.start_ns)
        if calls:
            if calls[0].start_ns < previous_end:
                raise ValueError(f"{path}: tool {calls[0].call_id!r} starts before its round can use tools")
            previous_end = max(call.end_ns for call in calls)
    return tuple(tuple(calls) for calls in calls_by_round.values())


def merge_windows(calls) -> list[tuple[int, int]]:
    merged = []
    for start, end in sorted((call.start_ns, call.end_ns) for call in calls if call.end_ns > call.start_ns):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def sampled_footprint(path: Path, calls: tuple[ToolCall, ...], hashes: dict) -> Footprint:
    windows = merge_windows(calls)
    starts = [start for start, _ in windows]
    times, active, idle = [], [], []
    for value, location in read_lines(path, hashes):
        row = object_fields(value, location, ("at_ns", "memory_bytes"))
        at = integer(row["at_ns"], f"{location}: at_ns")
        memory = integer(row["memory_bytes"], f"{location}: memory_bytes")
        if times and at < times[-1]:
            raise ValueError(f"{location}: samples must be sorted by at_ns")
        times.append(at)
        index = bisect_right(starts, at) - 1
        if index >= 0 and at < windows[index][1]:
            active.append(memory)
        else:
            idle.append(memory)
    if not active or not idle:
        raise ValueError(f"{path}: tool footprint requires both active and idle samples")
    idle.sort()
    midpoint = len(idle) // 2
    lower, upper = idle[(len(idle) - 1) // 2], idle[midpoint]
    resident, half = divmod(lower + upper, 2)
    resident += int(bool(half and resident % 2))
    peak = max(active)
    if peak < resident:
        raise ValueError(f"{path}: sampled tool peak is below the resident estimate")

    def covered(call: ToolCall) -> bool:
        index = bisect_left(times, call.start_ns)
        return index < len(times) and times[index] < call.end_ns

    return Footprint(resident, peak, len(idle), len(active), sum(not covered(call) for call in calls))


def read_footprint(directory: Path, memory, tools, hashes: dict) -> Footprint:
    location = f"{directory / 'manifest.json'}: memory"
    if not isinstance(memory, dict):
        raise ValueError(f"{location}: expected a JSON object")
    mode = choice(memory.get("mode"), ("none", "samples", "calibrated"), location)
    calls = tuple(call for group in tools for call in group)
    if bool(calls) != (mode != "none"):
        raise ValueError(f"{location}: use none exactly when the trajectory has no tool calls")
    path = directory / "memory.jsonl"
    if mode != "samples" and path.exists():
        raise ValueError(f"{path}: samples file requires memory mode samples")
    if mode == "none":
        object_fields(memory, location, ("mode",))
        return Footprint(0, 0, 0, 0, 0)
    fields = ("mode", "metric", "method", "source")
    if mode == "calibrated":
        fields += ("resident_bytes", "peak_bytes")
    object_fields(memory, location, fields)
    for field in ("metric", "method", "source"):
        text(memory[field], f"{location}.{field}")
    if mode == "samples":
        return sampled_footprint(path, calls, hashes)
    resident = integer(memory["resident_bytes"], f"{location}.resident_bytes")
    peak = integer(memory["peak_bytes"], f"{location}.peak_bytes")
    if peak < resident:
        raise ValueError(f"{location}: calibrated tool peak is below the resident estimate")
    return Footprint(resident, peak, None, None, None)


def read_trace(directory: Path, expected_id: str | None = None, hashes: dict | None = None) -> TraceData:
    if hashes is None:
        hashes = {}
    manifest = read_manifest(directory / "manifest.json", expected_id, hashes)
    rounds = read_inference(directory / "inference.jsonl", manifest["prefix_source"], hashes)
    tools = read_tools(directory / "tools.jsonl", rounds, hashes)
    footprint = read_footprint(directory, manifest["memory"], tools, hashes)
    return TraceData(manifest, tuple(rounds.values()), tools, footprint)


def read_class(path: Path, class_id: str, members: list[str], hashes: dict) -> dict:
    metadata = object_fields(read_json(path, hashes), path, (
        "class_id", *CLASS_FIELDS, "trace_ids", "shared_prefix",
    ))
    identity = class_identity(metadata, path)
    if metadata["class_id"] != class_id or class_id_for(identity) != class_id:
        raise ValueError(f"{path}: class ID does not match its identity")
    if trace_ids(metadata["trace_ids"], f"{path}: trace_ids") != tuple(members):
        raise ValueError(f"{path}: class members differ from dataset index")
    location = f"{path}: shared_prefix"
    prefix = object_fields(metadata["shared_prefix"], location, ("status", "tokens"), ("sha256",))
    status = choice(prefix["status"], ("exact", "insufficient_traces", "missing_token_ids"), location)
    if (status == "insufficient_traces") != (len(members) == 1):
        raise ValueError(f"{location}: status disagrees with the number of class members")
    if status == "exact":
        if identity["tokenizer"] is None:
            raise ValueError(f"{location}: exact prefix requires a tokenizer/chat template")
        tokens = integer(prefix["tokens"], f"{location}.tokens")
        digest = prefix.get("sha256")
        if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
            raise ValueError(f"{location}: expected a SHA-256 digest")
        if tokens == 0 and digest != json_sha256([]):
            raise ValueError(f"{location}: invalid digest for the empty prefix")
    elif prefix["tokens"] is not None or "sha256" in prefix:
        raise ValueError(f"{location}: unknown prefix requires null tokens and no digest")
    return metadata


def choose_traces(declared, selection, path) -> tuple[str, ...]:
    chosen = tuple(declared) if selection is None else trace_ids(selection, "sources.trace_ids")
    unknown = set(chosen).difference(declared)
    if unknown:
        raise ValueError(f"{path}: unknown trace IDs {sorted(unknown)}")
    return chosen


def read_classified_dataset(root: Path, index: dict, selection, class_selection, hashes: dict) -> Dataset:
    path = root / "dataset.json"
    object_fields(index, path, ("schema_version", "traces"))
    entries = index["traces"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a nonempty list of traces")
    mapping: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    for position, entry in enumerate(entries):
        location = f"{path}: traces[{position}]"
        object_fields(entry, location, ("trace_id", "class_id"))
        name = trace_id(entry["trace_id"], f"{location}: trace_id")
        class_id = trace_id(entry["class_id"], f"{location}: class_id")
        if name in mapping:
            raise ValueError(f"{location}: duplicate trace ID {name!r}")
        mapping[name] = class_id
        members.setdefault(class_id, []).append(name)
    chosen = choose_traces(mapping, selection, path)
    if class_selection is not None:
        allowed = set(trace_ids(class_selection, "sources.class_ids", kind="class"))
        unknown = allowed.difference(members)
        if unknown:
            raise ValueError(f"{path}: unknown class IDs {sorted(unknown)}")
        if selection is None:
            chosen = tuple(name for name in chosen if mapping[name] in allowed)
        else:
            outside = [name for name in chosen if mapping[name] not in allowed]
            if outside:
                raise ValueError(f"{path}: trace IDs outside selected classes {outside}")

    classes = {}
    traces = []
    for name in chosen:
        class_id = mapping[name]
        directory = root / class_id
        if class_id not in classes:
            classes[class_id] = read_class(directory / "class.json", class_id, members[class_id], hashes)
        trace_path = directory / "traces" / name
        data = read_trace(trace_path, name, hashes)
        if class_id_for(class_identity(data.manifest, trace_path / "manifest.json")) != class_id:
            raise ValueError(f"{trace_path}: trace identity differs from its class")
        prefix = classes[class_id]["shared_prefix"]
        if prefix["status"] == "exact" and prefix["tokens"] > data.rounds[0].prompt:
            raise ValueError(f"{trace_path}: shared prefix is longer than the first prompt")
        traces.append(data)
    return Dataset(SCHEMA_VERSION, tuple(traces), hashes, {name: mapping[name] for name in chosen}, classes)


def read_dataset(root: Path, selection: tuple[str, ...] | None = None,
                 class_selection: tuple[str, ...] | None = None) -> Dataset:
    hashes: dict[str, str] = {}
    path = root / "dataset.json"
    manifest = read_json(path, hashes)
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise ValueError(f"{path}: missing or invalid schema_version")
    version = manifest["schema_version"]
    if version == SCHEMA_VERSION:
        return read_classified_dataset(root, manifest, selection, class_selection, hashes)
    if version != 1:
        raise ValueError(f"{path}: unsupported schema_version {manifest['schema_version']}")
    if class_selection is not None:
        raise ValueError(f"{path}: class selection requires Agent Trace v2")
    object_fields(manifest, path, ("schema_version", "trace_ids"))
    declared = trace_ids(manifest["trace_ids"], path)
    chosen = choose_traces(declared, selection, path)
    traces = tuple(read_trace(root / "traces" / name, name, hashes) for name in chosen)
    return Dataset(version, traces, hashes)
