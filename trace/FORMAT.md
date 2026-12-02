# Agent Trace v2

A dataset is an ordered set of agent executions grouped by tool environment
and agent harness. Each trace directory contains all measurements for one
replayable execution. Request and call IDs are local to that trace.

```text
dataset.json
<class_id>/class.json
<class_id>/traces/<trace_id>/manifest.json
<class_id>/traces/<trace_id>/inference.jsonl
<class_id>/traces/<trace_id>/tools.jsonl
<class_id>/traces/<trace_id>/memory.jsonl
```

All files use UTF-8. JSONL files have one JSON object per line and no blank
lines. Fields listed as optional may be omitted. Other fields are required for
their record type. Trace IDs match `[A-Za-z0-9][A-Za-z0-9_.-]*`. Other IDs and
labels are nonempty strings without control characters. Token counts, byte
counts, and time offsets are nonnegative integers.

## Dataset and class metadata

`dataset.json` contains `schema_version` (integer `2`) and `traces` (a
nonempty ordered list of objects with `trace_id` and `class_id`). Trace IDs
are unique across the dataset. Class and classification input IDs follow
the same identifier syntax as trace IDs.

Each `class.json` contains `class_id`, `tool_environment_id`,
`agent_harness_id`, `model`, `tokenizer`, `trace_ids`, and
`shared_prefix`. `trace_ids` lists all members in dataset order.
`tokenizer` identifies the combined tokenizer and serialization/chat
template revision, or is `null` when unknown. The exporter generates a
class ID by joining the first 32 characters of each environment and harness
ID and the SHA-256 of the identity object (environment ID, harness ID, model,
and tokenizer) with `--`. Digests use compact ASCII JSON with sorted keys.

`shared_prefix` describes the common range from the start of every member's
**first complete inference input**. The exporter compares model input token
IDs including the chat template, role markers and any special tokens present
in the actual requests.

| `status` | `tokens` | `sha256` |
| --- | --- | --- |
| `exact` | Length of the longest common prefix, which can be zero | SHA-256 of the common token ID array, encoded as compact ASCII JSON |
| `insufficient_traces` | `null` for a single member | Omitted |
| `missing_token_ids` | `null` when any member of a multi-trace class lacks token IDs | Omitted |

The token array is kept with the source capture. The published class provides
the range `[0, tokens)` and its digest. The result applies to all class
members listed in the published dataset, including when an importer selects
only a subset.

## Trace metadata

| Manifest field | Meaning |
| --- | --- |
| `trace_id` | Dataset-level ID identifying this recorded execution. |
| `tool_environment_id`, `agent_harness_id` | Stable identifiers for the tool environment and prompt-producing agent harness revisions or configurations. Both are required in v2 datasets. |
| `historical_status` | One of `finished`, `historical_error`, `timeout`, `cancelled`, `unknown`. Describes the source run. |
| `framework`, `environment`, `model` | Labels for the source agent, workload environment, and model used to measure the token stream. |
| `token_count_source` | `api_usage` for reported counts or `tokenizer` for locally counted tokens. |
| `tokenizer` | Tokenizer and chat-template identifier. Required when locally counting or supplying exact first-prompt token IDs. Optional for API counts without token ID evidence. |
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
agent. The first turn has prefix 0. The cross-agent first-prompt prefix
is recorded in the class metadata. Later per-round prefixes are bounded by the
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
the objects above. Keep framework-specific parsing in the adapter. A new
layout or replay semantics requires a new dataset version. The reader
rejects unsupported versions and reports the input path and, for JSONL
record validation, the offending line or record ID.

The reader also accepts v1 datasets. Their root contains
`{"schema_version":1,"trace_ids":[...]}` and run directories under
`traces/<trace_id>/`. V1 selection uses trace IDs.
