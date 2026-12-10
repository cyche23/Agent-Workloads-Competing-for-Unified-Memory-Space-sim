"""Shared statistics for experiment reports."""

from math import floor

from .config import seconds
from .engine import RunResult
from .policies import BELADY_ORACLE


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


def belady_comparison_rows(runs: list[dict]) -> list[dict]:
    workloads = {}
    for run in runs:
        if run["policy"] in ("shared", BELADY_ORACLE):
            key = run["workload_fingerprint"], run["workload_id"]
            workloads.setdefault(key, {})[run["policy"]] = run

    rows = []
    for policies in workloads.values():
        shared, belady = policies.get("shared"), policies.get(BELADY_ORACLE)
        if shared is None or belady is None:
            continue
        assert shared["submitted"] == belady["submitted"]
        shared_ns, belady_ns = shared["total_e2e_ns"], belady["total_e2e_ns"]
        savings = None
        outcome = "incomplete"
        if shared_ns is not None and belady_ns is not None:
            savings = shared_ns - belady_ns
            if savings == 0:
                outcome = "tie"
            else:
                outcome = "win" if savings > 0 else "loss"
        rows.append({
            **{key: shared[key] for key in (
                "workload_name", "workload_fingerprint", "workload_id", "scenario", "concurrency", "seed", "submitted",
            )},
            **{f"{name}_{field}": run[field] for name, run in (("shared", shared), ("belady", belady))
               for field in ("case_id", "completed", "failure_reasons", "total_e2e_ns")},
            "savings_ns": savings,
            "outcome": outcome,
        })
    return rows


def format_belady_report(rows: list[dict]) -> str:
    lines = [
        "",
        "## 共享池 Belady 对照",
        "",
        "`shared` 使用 LRU，`belady_oracle` 从当前状态滚动预测两侧的下一次内存申请。"
        "预测保留真实容量且不启动新驱逐；依赖另一侧准入阻塞而无法确定返回时间的对象记为 `blocked`。"
        "驱逐顺序为 `never > blocked > known`，`never` 和 `blocked` 组内按 LRU 回收。"
        "两组使用相同的动态内存预算和准入规则。"
        "累计时延从各任务原始到达开始计时，双方全量完成时计算时延差。",
        "",
        "| Workload | Shared/Belady 完成数 | Shared 秒 | Belady 秒 | Shared − Belady 秒 |"
        " Belady 结果 | Shared 失败原因 | Belady 失败原因 |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    outcomes = {"win": "胜", "tie": "平", "loss": "负", "incomplete": "未完成"}
    for row in rows:
        times = " | ".join(
            f"{seconds(row[field]):,.3f}" if row[field] is not None else "—"
            for field in ("shared_total_e2e_ns", "belady_total_e2e_ns", "savings_ns")
        )
        lines.append(
            f"| {row['workload_id']} | {row['shared_completed']}/{row['belady_completed']}"
            f"（各提交 {row['submitted']}） | {times} | {outcomes[row['outcome']]} | "
            f"`{row['shared_failure_reasons']}` | `{row['belady_failure_reasons']}` |"
        )
    return "\n".join(lines) + "\n"
