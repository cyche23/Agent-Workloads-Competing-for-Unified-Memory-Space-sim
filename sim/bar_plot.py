"""Shared grouped bar layout for simulation comparison metrics."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BarSummary:
    mean: float | None
    completed: int
    submitted: int


BarPanels = dict[str, dict[tuple[int, str], BarSummary]]


def grouped_bar_figure(panels: BarPanels, *,
                       title: str, ylabel: str):
    if not panels or any(not groups for groups in panels.values()):
        raise ValueError("no metric samples to plot")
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
    figure.supylabel(ylabel)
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
                summary = groups.get((level, strategy))
                if summary is None:
                    continue
                mean = summary.mean
                x = position + offset
                if mean is not None:
                    axis.bar(x, mean, width * 0.94, color=color)
                incomplete = summary.completed != summary.submitted
                if len(strategies) <= 4 or incomplete or mean is None:
                    annotation = "N/A" if mean is None else f"{mean:.4g}"
                    if incomplete:
                        annotation += f"\n{summary.completed}/{summary.submitted}"
                    axis.annotate(annotation, (x, mean or 0), xytext=(0, 3), textcoords="offset points",
                                  ha="center", va="bottom", fontsize=8,
                                  rotation=90 if rotate_labels else 0)
        title_parts = label.rsplit(" [", 1)
        display_label = (f"{title_parts[0]} [{title_parts[1][:12]}]"
                         if len(title_parts) == 2 and len(title_parts[1]) == 65 else label)
        axis.set_title(display_label)
        axis.set_xticks(range(len(levels)), levels)
        axis.set_xlim(-0.5, len(levels) - 0.5)
        maximum = max(summary.mean or 0 for summary in groups.values())
        axis.set_ylim(0, maximum * 1.27 or 1)
        if not axis.has_data():
            axis.set_yticks([])
        axis.set_xlabel("Concurrent traces")
        axis.grid(axis="y", color="#e5e7eb")
        axis.set_axisbelow(True)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    return figure
