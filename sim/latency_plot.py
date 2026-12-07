"""Compare the mean latency of completed trace replays from simulation CSVs."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean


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
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch
    except ImportError as error:
        raise ValueError("install the plotting dependencies from requirements-viz.txt") from error

    strategies = list(dict.fromkeys(strategy for groups in panels.values() for _, strategy in groups))
    columns = min(len(panels), 3)
    rows = (len(panels) + columns - 1) // columns
    panel_width = 10 if columns == 1 else 5.2
    figure = Figure(figsize=(columns * panel_width, 1.1 + 3 * rows), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)
    figure.suptitle(title, fontsize=16, fontweight="bold")
    figure.supylabel("Mean latency per completed trace (s)")
    colors = [f"C{index % 10}" for index in range(len(strategies))]
    handles = [Patch(facecolor=color, label=strategy) for strategy, color in zip(strategies, colors)]
    figure.legend(handles=handles, loc="outside lower center", frameon=False, ncols=min(5, len(handles)))
    width = 0.8 / len(strategies)
    for axis, (label, groups) in zip(axes.flat, panels.items()):
        levels = sorted({level for level, _ in groups})
        rotate_labels = len(strategies) > 4 or len(levels) * len(strategies) > 2.5 * panel_width
        for index, (strategy, color) in enumerate(zip(strategies, colors)):
            offset = (index - (len(strategies) - 1) / 2) * width
            for position, level in enumerate(levels):
                latency = groups.get((level, strategy))
                if latency is None:
                    continue
                mean = latency.mean_s
                x = position + offset
                if mean is not None:
                    axis.bar(x, mean, width * 0.94, color=color)
                incomplete = latency.completed != latency.submitted
                if len(strategies) <= 4 or incomplete:
                    annotation = "N/A" if mean is None else f"{mean:.4g}"
                    if incomplete:
                        annotation += f"\n{latency.completed}/{latency.submitted}"
                    axis.annotate(annotation, (x, mean or 0), xytext=(0, 3), textcoords="offset points",
                                  ha="center", va="bottom", fontsize=8,
                                  rotation=90 if rotate_labels else 0)
        title_parts = label.rsplit(" [", 1)
        display_label = (f"{title_parts[0]} [{title_parts[1][:12]}]"
                         if len(title_parts) == 2 and len(title_parts[1]) == 65 else label)
        axis.set_title(display_label)
        axis.set_xticks(range(len(levels)), levels)
        axis.set_xlim(-0.5, len(levels) - 0.5)
        maximum = max(latency.mean_s or 0 for latency in groups.values())
        axis.set_ylim(0, maximum * 1.27 or 1)
        if not axis.has_data():
            axis.set_yticks([])
        axis.set_xlabel("Concurrent traces")
        axis.grid(axis="y", color="#e5e7eb")
        axis.set_axisbelow(True)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    return figure


def plot_latency(runs: list[Path], out: Path) -> None:
    figure = latency_figure(read_latencies(runs))
    out.mkdir(parents=True, exist_ok=False)
    figure.savefig(out / "mean_trace_e2e.png", dpi=160)
