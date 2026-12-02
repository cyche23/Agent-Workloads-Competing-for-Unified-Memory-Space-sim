# Agent Trace v1

A dataset is an ordered set of agent executions. Each trace directory contains
all measurements for one replayable execution, with IDs local to that trace
except for its dataset-level trace ID.

```text
dataset.json
traces/<trace_id>/manifest.json
traces/<trace_id>/inference.jsonl
traces/<trace_id>/tools.jsonl
traces/<trace_id>/memory.jsonl
```

All files use UTF-8. JSONL files have one JSON object per line and no blank
lines. Fields listed as optional may be omitted. Other fields are required for
their record type. Trace IDs match `[A-Za-z0-9][A-Za-z0-9_.-]*`. Other IDs and
labels are nonempty strings without control characters. Token counts, byte
counts, and time offsets are nonnegative integers.

## Dataset and trace metadata

`dataset.json` contains `schema_version` (integer `1`) and `trace_ids` (a
nonempty ordered list of unique trace IDs). Each ID identifies a directory
under `traces/`, and its manifest repeats the ID.

| Manifest field | Meaning |
| --- | --- |
| `trace_id` | Dataset-level ID identifying this recorded execution. |
| `historical_status` | One of `finished`, `historical_error`, `timeout`, `cancelled`, `unknown`. Describes the source run. |
| `framework`, `environment`, `model` | Labels for the source agent, workload environment, and model used to measure the token stream. |
| `token_count_source` | `api_usage` for reported counts or `tokenizer` for locally counted tokens. |
| `tokenizer` | Tokenizer and chat-template identifier when locally counting, optional for API counts. |
| `prefix_source` | `token_match` for a measured common token prefix, `provider_cache_proxy` for a provider count used as a proxy, or `unavailable`. |
| `exporter_version`, `source` | Producer version and a source run or dataset reference. |
| `memory` | Evidence for the agent tool environment's memory, described below. |
| `excluded_api_calls` | Optional count of source API calls excluded by the adapter. Defaults to zero. |
| `legacy_source_sha256` | Optional mapping from legacy input names to lowercase SHA-256 hex digests. |

Represent a closed sequence of rounds with known token counts and completed
tool intervals. For a failed or interrupted run, the historical status can
annotate a captured, replayable prefix. Its simulated completion means the
captured rounds finished under the simulated resource constraints. Normalized
exports carry measurements and identifying metadata only.

## Inference and tools

`inference.jsonl` contains at least one record, in ascending contiguous
`turn` order starting at 1. Each record has a unique `request_id`,
`prompt_tokens` (the full model input), `output_tokens` (the generated
tokens counted as decode work), and `prefix_tokens`. A prefix is the
contiguous part of this input reusable from the previous turn of the same
agent. The first turn has prefix 0. Later prefixes are bounded by the
smaller of the current input and previous input plus output. Use `null`
for an unknown prefix. The simulator replays it as zero and reports the
number of unknown rounds. An unavailable prefix source permits only zero
or unknown prefixes.

`tools.jsonl` contains one record per call with a unique `call_id`, the
emitting `request_id`, `name`, `start_ns`, and `end_ns`. Use an empty
file for traces without calls. Times use a shared per-trace monotonic
origin. A tool window is half-open and measures wall time from dispatch
to return. Calls within one round can overlap. Their replay duration is
the length of the union of their windows. Across rounds, calls must
follow inference order. If an inference record has a timestamp, it
contains both `start_ns` and `end_ns` on the same clock. The reader
checks every supplied interval against known earlier intervals. A
round's tools must start after its inference and end before the next
round begins, where equality at boundaries is allowed.

Inference timing metadata describes the source execution. Replay uses
configured model throughput for inference and uses tool-window durations
for tools. Each trace describes one serial inference stream. Multiple
agents can use separate traces in the same dataset.

## Tool memory

The memory scope is the total attributable footprint of this agent's tool
environment in the assumed co-located memory budget. Measure the environment
and its attributable workers with a consistent metric. Exclude inference
model weights, inference KV, and other agents' or host workloads' memory.

- `{"mode": "samples", "metric": "...", "method": "...", "source": "..."}`
  requires `memory.jsonl`. Each row has `at_ns` and `memory_bytes`.
  Record valid samples in chronological order while the environment is
  resident. A sample is active when its timestamp falls inside any tool
  window and idle otherwise. Both classes need at least one sample.
  Resident bytes are the idle median rounded to an integer using ties to
  even. Peak bytes are the maximum active sample. Peak must be at least
  resident. The reader also counts calls with zero samples inside their
  own windows.
- `{"mode": "calibrated", "metric": "...", "method": "...", "source": "...", "resident_bytes": 0, "peak_bytes": 0}`
  uses measured resident and peak bytes from the same tool environment.
  The placeholders stand for the actual measured quantities. Peak must be
  at least resident. Sample coverage is unknown.
- `{"mode": "none"}` applies to a trace without tool calls. Both footprints
  are zero. The calibrated and none modes omit `memory.jsonl`.

The simulator uses one resident and one active footprint per trace.
Recovery cost, target hardware, and inference KV bytes per token remain
experiment parameters.

## Evolution

An exporter accepts framework-specific logs or runtime hooks and produces
the v1 objects above. Keep framework-specific parsing in the adapter. A new
layout or replay semantics requires a new dataset version. The reader
rejects unsupported versions and reports the input path and, for JSONL
record validation, the offending line or record ID.
