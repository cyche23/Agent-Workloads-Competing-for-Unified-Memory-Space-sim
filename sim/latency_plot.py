"""Compare the mean latency of completed trace replays from simulation CSVs."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from .bar_plot import BarSummary, grouped_bar_figure


@dataclass(frozen=True)
class TraceLatency:
    mean_s: float | None
    completed: int
    submitted: int


def read_latencies(runs: list[Path]) -> dict[str, dict[tuple[int, str], TraceLatency]]:
    samples = defaultdict(lambda: defaultdict(list))
    labels = {}
    for run in runs:
        path = run / "agents.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            required = {"scenario", "concurrency", "case_id", "outcome", "e2e_s"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"{path}: missing trace latency columns")
            row = None
            for row in reader:
                strategy = row["case_id"].rsplit("/", 1)[-1]
                key = (int(row["concurrency"]), strategy)
                latency = float(row["e2e_s"]) if row["outcome"] == "completed" else None
                fingerprint = row.get("workload_fingerprint") or "legacy"
                panel = (row["scenario"], fingerprint)
                labels.setdefault(panel, row.get("workload_name") or "legacy")
                samples[panel][key].append(latency)
            if row is None:
                raise ValueError(f"{path}: no trace replays to plot")

    panels = {}
    for (scenario, fingerprint), groups in samples.items():
        if fingerprint != "legacy":
            scenario = f"{scenario} / {labels[scenario, fingerprint]} [{fingerprint}]"
        panels[scenario] = {}
        for key, values in groups.items():
            completed = [value for value in values if value is not None]
            panels[scenario][key] = TraceLatency(fmean(completed) if completed else None, len(completed), len(values))
    return panels


def latency_figure(panels: dict[str, dict[tuple[int, str], TraceLatency]], *,
                   title: str = "Mean trace end-to-end latency"):
    summaries = {
        label: {key: BarSummary(value.mean_s, value.completed, value.submitted)
                for key, value in groups.items()}
        for label, groups in panels.items()
    }
    return grouped_bar_figure(summaries, title=title, ylabel="Mean latency per completed trace (s)")


def plot_latency(runs: list[Path], out: Path) -> None:
    figure = latency_figure(read_latencies(runs))
    out.mkdir(parents=True, exist_ok=False)
    figure.savefig(out / "mean_trace_e2e.png", dpi=160)
