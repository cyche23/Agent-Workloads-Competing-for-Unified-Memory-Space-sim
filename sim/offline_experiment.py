"""Paired offline-oracle experiments and their latency bounds."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .config import Profile, seconds
from .engine import OFFLINE_POLICIES, Arrival, Policy, Simulator
from .offline_oracle import DEFAULT_ROLLOUTS, Candidate, completion_signature, search_variant, total_flow_ns
from .oracle_bound import DEFAULT_SOLVE_S, Bound, lower_bound


@dataclass(frozen=True)
class OfflineOptions:
    rollouts: int = DEFAULT_ROLLOUTS
    bound: str = "cp-sat"
    solve_s: float = DEFAULT_SOLVE_S
    workers: int = 1

    def validate(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.rollouts, self.workers)):
            raise ValueError("oracle rollout and worker counts must be positive integers")
        if self.bound not in ("analytic", "cp-sat") or not isfinite(self.solve_s) or self.solve_s <= 0:
            raise ValueError("oracle bound requires a supported method and a finite positive solve time")


@dataclass(frozen=True)
class Prepared:
    baseline: tuple[tuple[int, int, str], ...]
    no_prefetch: Candidate
    no_prefetch_rollouts: int
    oracle: Candidate
    oracle_rollouts: int
    bound: Bound


def prepare(profile: Profile, arrivals: tuple[Arrival, ...], options: OfflineOptions) -> Prepared:
    baseline = Simulator(profile, Policy(OFFLINE_POLICIES[0]), arrivals, measure_memory=False).run()
    no_prefetch, no_prefetch_rollouts = search_variant(
        profile, arrivals, Policy(OFFLINE_POLICIES[1]), budget=options.rollouts, replay=False,
    )
    oracle, oracle_rollouts = search_variant(
        profile, arrivals, Policy(OFFLINE_POLICIES[2]), budget=options.rollouts,
        warm_start=no_prefetch.schedule, replay=False,
    )
    baseline_flow = total_flow_ns(baseline)
    if baseline_flow is not None:
        assert no_prefetch.flow is not None and no_prefetch.flow <= baseline_flow
    if no_prefetch.flow is not None:
        assert oracle.flow is not None and oracle.flow <= no_prefetch.flow
    bound = lower_bound(profile, arrivals, oracle.flow, method=options.bound, solve_s=options.solve_s)
    return Prepared(completion_signature(baseline), no_prefetch, no_prefetch_rollouts, oracle, oracle_rollouts, bound)


def comparison_rows(runs: list[dict]) -> list[dict]:
    grouped = {}
    for run in runs:
        grouped.setdefault(run["workload_id"], {})[run["policy"]] = run
    rows = []
    for cases in grouped.values():
        baseline, ablation, oracle = (cases[policy] for policy in OFFLINE_POLICIES)
        assert baseline["submitted"] == oracle["submitted"] == ablation["submitted"]
        base_ns, oracle_ns = baseline["total_e2e_ns"], oracle["total_e2e_ns"]
        ablation_ns, lower_ns = ablation["total_e2e_ns"], oracle["latency_lower_bound_ns"]
        saved = base_ns - oracle_ns if base_ns is not None and oracle_ns is not None else None
        gap = oracle_ns - lower_ns if oracle_ns is not None else None
        upper = base_ns - lower_ns if saved is not None else None
        if saved is None:
            outcome = "incomplete"
        elif saved == 0:
            outcome = "tie"
        else:
            outcome = "win" if saved > 0 else "loss"
        rows.append({
            **{key: oracle[key] for key in ("workload_id", "scenario", "concurrency", "seed", "submitted")},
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
        })
    return rows


def acceptance(rows: list[dict], quick: bool) -> dict:
    primary = [row for row in rows if row["scenario"] in ("burst", "staggered") and row["concurrency"] > 3]
    summary = {
        "acceptance": "not_evaluated",
        "primary_workloads": len(primary),
        "submitted": sum(row["submitted"] for row in primary),
        **{field: sum(row[field] for row in primary) for field in ("baseline_completed", "oracle_completed")},
        **{field: sum(row["outcome"] == outcome for row in primary)
           for field, outcome in (("wins", "win"), ("ties", "tie"), ("losses", "loss"),
                                  ("incomplete_workloads", "incomplete"))},
    }
    if quick or not primary:
        return summary
    summary["acceptance"] = "failed"
    if any(row["outcome"] == "incomplete" for row in primary):
        return summary

    for field in ("baseline_total_e2e_ns", "oracle_total_e2e_ns", "latency_lower_bound_ns",
                  "realized_savings_ns", "max_savings_ns", "remaining_gap_ns"):
        summary[field] = sum(row[field] for row in primary)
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


def write_offline_report(path: Path, rows: list[dict], summary: dict, options: OfflineOptions) -> None:
    verdict = {"passed": "通过", "failed": "失败", "not_evaluated": "未验收"}[summary["acceptance"]]
    lines = [
        "# 全轨迹 Oracle",
        "",
        f"主矩阵验收 **{verdict}**。统计包括 burst 和 staggered 中并发大于 3 的全部场景与种子。",
        f"基线完成 {summary['baseline_completed']}/{summary['submitted']} 个任务，"
        f"oracle 完成 {summary['oracle_completed']}/{summary['submitted']} 个任务。",
        f"场景实例中胜 {summary['wins']}、平 {summary['ties']}、负 {summary['losses']}，"
        f"另有 {summary['incomplete_workloads']} 个未全量完成。",
        "",
        "每个任务从原始到达计时。可行调度按相同的 DRAM、GPU、磁盘和工作量回放。",
        f"每个变体的回放预算为 {options.rollouts}，下界方法为 `{options.bound}`。",
        "",
    ]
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
        "| Workload | 基线/无预取/Oracle 完成数 | B 秒 | 无预取秒 | U 秒 | L 秒 | B−U 秒 | U−L 秒 | 下界状态 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in rows:
        completion = "/".join(str(row[f"{name}_completed"]) for name in ("baseline", "no_prefetch", "oracle"))
        times = " | ".join(display_ns(row[field]) for field in (
            "baseline_total_e2e_ns", "no_prefetch_total_e2e_ns", "oracle_total_e2e_ns",
            "latency_lower_bound_ns", "realized_savings_ns", "remaining_gap_ns",
        ))
        lines.append(f"| {row['workload_id']} | {completion} | {times} | {row['bound_status']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
