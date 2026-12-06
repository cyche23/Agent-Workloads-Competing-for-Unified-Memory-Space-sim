"""Editable inputs for the agent trace replay experiment."""

from pathlib import Path

from sim.config import ExecutionConfig, Experiment, OracleConfig, Profile, RunConfig, Sources

TRACE_ROOT = Path(__file__).resolve().parent / "trace"

CONFIG = RunConfig(
    experiment=Experiment(
        sources=Sources(dataset=TRACE_ROOT),
        profile=Profile(
            dram_gib=32,
            static_gib=16,  # 按照1.7B模型运行在32GB设备上考虑
            kv_bytes_per_token=109 * 1024,
            # Aggregate token/s indexed by batch size 1 through 8. Only size 1
            # is anchored to the historical Jetson replay.
            prefill_tps=(6000, 6375, 6750, 6750, 6750, 6750, 6750, 6750),
            decode_tps=(32, 40, 40, 40, 40, 40, 40, 40),
            max_batch=8,
            prefill_chunk_tokens=2048,
            kv_evict_s=0.200,
            tool_save_s=0.878,
            tool_write_s=1.263,
            tool_release_s=0.147,
            tool_read_s=1.263,
            tool_restore_s=0.490,
            tool_restore_peak_mib=376.125,
            prefix_fraction=1.0,
        ),
        concurrency=(4, 6, 8),
        inference_splits=(50, 60, 70, 80, 90, 95),
        seeds=(0, 1, 2),
        stagger_max_s=10,
        sensitivity_concurrency=(4, 6, 8),
        sensitivity_dram_gib=(24,),
        sensitivity_prefix_fraction=0.5,
        sensitivity_restore_factors=(0.5, 2.0),
    ),
    oracle=OracleConfig(rollouts=512, bound="analytic", solve_s=20),
    execution=ExecutionConfig(workers=None),  # 自动选择最多 8 个进程，并限制到 workload 数量
)
