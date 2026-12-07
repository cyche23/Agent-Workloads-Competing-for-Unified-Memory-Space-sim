"""Paired offline-oracle experiments and their latency bounds."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import OracleConfig, Profile, seconds
from .engine import Arrival
from .offline_oracle import Candidate, search_variant
from .oracle_bound import Bound, lower_bound
from .policies import COMPARISONS, ComparisonSpec, Policy
from .report import best_fixed_split


@dataclass(frozen=True)
class Prepared:
    no_prefetch: Candidate
    no_prefetch_rollouts: int
    oracle: Candidate
    oracle_rollouts: int
    bound: Bound


def prepare(profile: Profile, arrivals: tuple[Arrival, ...], options: OracleConfig) -> Prepared:
    no_prefetch, no_prefetch_rollouts = search_variant(
        profile, arrivals, Policy("oracle_offline_no_prefetch"), budget=options.rollouts, replay=False,
    )
    oracle, oracle_rollouts = search_variant(
        profile, arrivals, Policy("oracle_offline"), budget=options.rollouts,
        warm_start=no_prefetch.schedule, replay=False,
    )
    if no_prefetch.flow is not None:
        assert oracle.flow is not None and oracle.flow <= no_prefetch.flow
    bound = lower_bound(profile, arrivals, oracle.flow, method=options.bound, solve_s=options.solve_s)
    return Prepared(no_prefetch, no_prefetch_rollouts, oracle, oracle_rollouts, bound)


def comparison_rows(runs: list[dict], comparisons: tuple[ComparisonSpec, ...] = COMPARISONS) -> list[dict]:
    grouped = {}
    fixed = defaultdict(lambda: defaultdict(list))
    for run in runs:
        name, split = run["policy"], run["inference_percent"]
        identity = run.get("workload_fingerprint", "legacy")
        grouped.setdefault((identity, run["workload_id"]), {})[name, split] = run
        if name == "fixed":
            fixed[identity, run["scenario"], run["concurrency"]][split].append(run)
    best = {key: best_fixed_split(splits) for key, splits in fixed.items()}
    rows = []
    for cases in grouped.values():
        for spec in comparisons:
            oracle = cases.get((spec.oracle, None))
            ablation = cases.get((spec.ablation, None))
            if oracle is None or ablation is None:
                continue
            split = best.get((oracle.get("workload_fingerprint", "legacy"), oracle["scenario"],
                              oracle["concurrency"])) if spec.baseline == "fixed" else None
            baseline = cases.get((spec.baseline, split))
            if baseline is not None:
                rows.append(compare(baseline, ablation, oracle))
    return rows


def compare(baseline: dict, ablation: dict, oracle: dict) -> dict:
    assert baseline["submitted"] == oracle["submitted"] == ablation["submitted"]
    base_ns, oracle_ns = baseline["total_e2e_ns"], oracle["total_e2e_ns"]
    ablation_ns, lower_ns = ablation["total_e2e_ns"], oracle["latency_lower_bound_ns"]
    saved = base_ns - oracle_ns if base_ns is not None and oracle_ns is not None else None
    gap = oracle_ns - lower_ns if oracle_ns is not None else None
    upper = base_ns - lower_ns if base_ns is not None else None
    if saved is None:
        outcome = "incomplete"
    elif saved == 0:
        outcome = "tie"
    else:
        outcome = "win" if saved > 0 else "loss"
    return {
        "workload_name": oracle.get("workload_name", "legacy"),
        "workload_fingerprint": oracle.get("workload_fingerprint", "legacy"),
        **{key: oracle[key] for key in ("workload_id", "scenario", "concurrency", "seed", "submitted")},
        "baseline_policy": baseline["policy"],
        "baseline_inference_percent": baseline["inference_percent"],
        "baseline_case_id": baseline["case_id"],
        "baseline_completed": baseline["completed"],
        "no_prefetch_completed": ablation["completed"],
        "oracle_completed": oracle["completed"],
        "baseline_failure_reasons": baseline["failure_reasons"],
        "no_prefetch_failure_reasons": ablation["failure_reasons"],
        "oracle_failure_reasons": oracle["failure_reasons"],
        "baseline_total_e2e_ns": base_ns,
        "no_prefetch_total_e2e_ns": ablation_ns,
        "oracle_total_e2e_ns": oracle_ns,
        "latency_lower_bound_ns": lower_ns,
        "analytic_lower_bound_ns": oracle["analytic_lower_bound_ns"],
        "memory_lower_bound_ns": oracle["memory_lower_bound_ns"],
        "bound_status": oracle["bound_status"],
        "realized_savings_ns": saved,
        "max_savings_ns": upper,
        "remaining_gap_ns": gap,
        "realized_savings_fraction": saved / base_ns if saved is not None and base_ns else None,
        "max_savings_fraction": upper / base_ns if upper is not None and base_ns else None,
        "remaining_gap_fraction_of_oracle": gap / oracle_ns if gap is not None and oracle_ns else None,
        "prefetch_savings_ns": ablation_ns - oracle_ns if ablation_ns is not None and oracle_ns is not None else None,
        "baseline_active_utilization": baseline["mean_active_utilization"],
        "oracle_active_utilization": oracle["mean_active_utilization"],
        "baseline_productive_utilization": baseline["mean_productive_utilization"],
        "oracle_productive_utilization": oracle["mean_productive_utilization"],
        "oracle_rollouts": oracle["oracle_rollouts"],
        "no_prefetch_rollouts": ablation["oracle_rollouts"],
        "outcome": outcome,
    }


def acceptance(rows: list[dict], *, evaluate: bool) -> dict:
    summary = {
        "acceptance": "not_evaluated",
        "primary_workloads": len(rows),
        "submitted": sum(row["submitted"] for row in rows),
        **{field: sum(row[field] for row in rows) for field in ("baseline_completed", "oracle_completed")},
        **{field: sum(row["outcome"] == outcome for row in rows)
           for field, outcome in (("wins", "win"), ("ties", "tie"), ("losses", "loss"),
                                  ("incomplete_workloads", "incomplete"))},
    }
    if not evaluate or not rows:
        return summary
    summary["acceptance"] = "failed"
    if any(row["outcome"] == "incomplete" for row in rows):
        return summary

    for field in ("baseline_total_e2e_ns", "oracle_total_e2e_ns", "latency_lower_bound_ns",
                  "realized_savings_ns", "max_savings_ns", "remaining_gap_ns"):
        summary[field] = sum(row[field] for row in rows)
    if summary["realized_savings_ns"] > 0:
        summary["acceptance"] = "passed"
    if summary["baseline_total_e2e_ns"]:
        summary["realized_savings_fraction"] = summary["realized_savings_ns"] / summary["baseline_total_e2e_ns"]
        summary["max_savings_fraction"] = summary["max_savings_ns"] / summary["baseline_total_e2e_ns"]
    if summary["oracle_total_e2e_ns"]:
        summary["remaining_gap_fraction_of_oracle"] = summary["remaining_gap_ns"] / summary["oracle_total_e2e_ns"]
    return summary


def display_ns(value: int | None) -> str:
    return f"{seconds(value):,.3f}" if value is not None else "—"


def write_offline_report(path: Path, rows: list[dict], summaries: dict[str, dict], options: OracleConfig) -> None:
    lines = [
        "# 全轨迹 Oracle",
        "",
        "`oracle_offline_no_prefetch` 搜索准入和驱逐调度，`oracle_offline` 还会搜索工具与 KV 预取。",
        "固定分区和共享池使用与 oracle 相同的 DRAM、GPU、磁盘和到达序列。"
        "固定分区按并发度汇总各 seed，依次按完成数、goodput 择优，同分取较小的推理份额。",
        "每个任务从原始到达计时。仅在对比双方都完成全部任务时计算累计时延节省。"
        "主矩阵统计覆盖 burst 的所有并发度与 seed，所有任务在时刻 0 同时到达。",
        f"每个 oracle 变体的回放预算为 {options.rollouts}，下界方法为 `{options.bound}`。",
        "",
    ]
    for name, fingerprint in dict.fromkeys((row["workload_name"], row["workload_fingerprint"]) for row in rows):
        lines.extend([f"Workload 配方：`{name}`；指纹：`{fingerprint}`。", ""])
    for name, summary in summaries.items():
        verdict = {"passed": "通过", "failed": "失败", "not_evaluated": "未验收"}[summary["acceptance"]]
        lines.extend([
            f"## 基线 `{name}`",
            "",
            f"主矩阵验收 **{verdict}**。基线完成 {summary['baseline_completed']}/{summary['submitted']} 个任务，"
            f"oracle 完成 {summary['oracle_completed']}/{summary['submitted']} 个任务。",
            f"Oracle 胜 {summary['wins']}、平 {summary['ties']}、负 {summary['losses']}，"
            f"另有 {summary['incomplete_workloads']} 个 workload 至少一方未全量完成。",
            "",
        ])
        if "realized_savings_ns" in summary:
            realized = summary.get("realized_savings_fraction", 0)
            upper = summary.get("max_savings_fraction", 0)
            gap_fraction = summary.get("remaining_gap_fraction_of_oracle", 0)
            lines.extend([
                f"基线 B 为 {display_ns(summary['baseline_total_e2e_ns'])} 秒，"
                f"可行时延 U 为 {display_ns(summary['oracle_total_e2e_ns'])} 秒，"
                f"可证下界 L 为 {display_ns(summary['latency_lower_bound_ns'])} 秒。",
                f"已实现节省 B−U 为 {display_ns(summary['realized_savings_ns'])} 秒（{realized:.2%}），"
                f"最大可能节省至多为 {display_ns(summary['max_savings_ns'])} 秒（{upper:.2%}）。",
                f"距最优仍可能节省至多 {display_ns(summary['remaining_gap_ns'])} 秒（当前可行时延的 {gap_fraction:.2%}）。",
                "",
            ])
    lines.extend([
        "## 逐 Workload 对比", "",
        "| Workload | 基线 | 基线/无预取/Oracle 完成数 | B 秒 | 无预取秒 | U 秒 | L 秒 | B−U 秒 | U−L 秒 | 下界状态 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in rows:
        completion = "/".join(str(row[f"{name}_completed"]) for name in ("baseline", "no_prefetch", "oracle"))
        times = " | ".join(display_ns(row[field]) for field in (
            "baseline_total_e2e_ns", "no_prefetch_total_e2e_ns", "oracle_total_e2e_ns",
            "latency_lower_bound_ns", "realized_savings_ns", "remaining_gap_ns",
        ))
        baseline = row["baseline_case_id"].rsplit("/", 1)[-1]
        lines.append(f"| {row['workload_id']} | {baseline} | {completion} | {times} | {row['bound_status']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
