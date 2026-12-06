"""Shared statistics for experiment reports."""

from math import floor

from .engine import RunResult


def total_flow_ns(result: RunResult) -> int | None:
    if all(job.outcome == "completed" for job in result.jobs):
        return sum(job.terminal_at - job.arrival.at_ns for job in result.jobs)
    return None


def quantile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    left = floor(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def best_fixed_split(splits: dict[int, list[dict]]) -> int:
    def score(percent: int) -> tuple[int, float, int]:
        completed = sum(row["completed"] for row in splits[percent])
        makespan = sum(row["makespan_s"] for row in splits[percent])
        return completed, 60 * completed / makespan if makespan else 0, -percent

    return max(splits, key=score)
