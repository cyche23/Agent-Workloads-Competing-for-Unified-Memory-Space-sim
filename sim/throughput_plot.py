"""Compare inference requests and tool execution rounds per simulation second."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .bar_plot import BarPanels, BarSummary, grouped_bar_figure


def count_tool_rounds(log: Path, case_ids: set[str]) -> Counter:
    counts = Counter()
    started, drained = set(), set()
    with gzip.open(log, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                case_id, event = row["case_id"], row["event"]
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{log}:{line_number}: invalid event row") from error
            if case_id not in case_ids:
                continue
            if event == "case_start":
                if case_id in started:
                    raise ValueError(f"{log}: {case_id}: duplicate case header")
                started.add(case_id)
            elif event in ("tool_finish", "drained"):
                if case_id not in started or case_id in drained:
                    raise ValueError(f"{log}: {case_id}: event outside an active case")
                if event == "tool_finish":
                    counts[case_id] += 1
                else:
                    drained.add(case_id)
    missing = case_ids - drained
    if missing:
        raise ValueError(f"{log}: missing complete event logs for cases: {', '.join(sorted(missing))}")
    return counts


def read_throughputs(runs: list[Path]) -> tuple[BarPanels, BarPanels]:
    samples = defaultdict(lambda: defaultdict(list))
    labels = {}
    for run in runs:
        path = run / "runs.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            required = {"scenario", "concurrency", "case_id", "makespan_s",
                        "rounds_executed", "completed", "submitted"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"{path}: missing throughput columns")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{path}: no runs to plot")
        case_ids = {row["case_id"] for row in rows}
        if len(case_ids) != len(rows) or not all(case_ids):
            raise ValueError(f"{path}: case IDs must be nonempty and unique")
        parsed = []
        for row in rows:
            try:
                duration = float(row["makespan_s"])
                rounds = int(row["rounds_executed"])
                completed, submitted = int(row["completed"]), int(row["submitted"])
                concurrency = int(row["concurrency"])
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}: {row['case_id']}: invalid throughput metrics") from error
            if (not math.isfinite(duration) or duration < 0 or rounds < 0
                    or not 0 <= completed <= submitted or submitted < 1 or concurrency < 1):
                raise ValueError(f"{path}: {row['case_id']}: invalid throughput metrics")
            parsed.append((row, duration, rounds, completed, submitted, concurrency))
        log = run / "events.jsonl.gz"
        try:
            tool_rounds = count_tool_rounds(log, case_ids)
        except EOFError as error:
            raise ValueError(f"{log}: truncated event log") from error
        for row, duration, rounds, completed, submitted, concurrency in parsed:
            panel = (row["scenario"], row.get("workload_fingerprint") or "legacy")
            labels.setdefault(panel, row.get("workload_name") or "legacy")
            key = (concurrency, row["case_id"].rsplit("/", 1)[-1])
            inference = rounds / duration if duration else None
            tools = tool_rounds[row["case_id"]] / duration if duration else None
            samples[panel][key].append((inference, tools, completed, submitted))
    if not samples:
        raise ValueError("no runs to plot")

    panels = ({}, {})
    for (scenario, fingerprint), groups in samples.items():
        label = (scenario if fingerprint == "legacy"
                 else f"{scenario} / {labels[scenario, fingerprint]} [{fingerprint}]")
        for side, result in enumerate(panels):
            result[label] = {}
            for key, values in groups.items():
                rates = [value[side] for value in values if value[side] is not None]
                result[label][key] = BarSummary(
                    fmean(rates) if rates else None,
                    sum(value[2] for value in values), sum(value[3] for value in values),
                )
    return panels


def plot_throughput(runs: list[Path], out: Path) -> None:
    inference, tools = read_throughputs(runs)
    figures = [
        ("inference_throughput.png", grouped_bar_figure(
            inference, title="Inference request throughput", ylabel="Request throughput (steps/s)")),
        ("tool_throughput.png", grouped_bar_figure(
            tools, title="Tool execution round throughput", ylabel="Request throughput (steps/s)")),
    ]
    out.mkdir(parents=True, exist_ok=False)
    for filename, figure in figures:
        figure.savefig(out / filename, dpi=160)
