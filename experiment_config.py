"""Editable inputs for the agent trace replay experiment."""

from pathlib import Path

from sim.config import ExecutionConfig, Experiment, OracleConfig, Profile, RunConfig
from sim.timing import load_resource_timing

ORIN_TIMING = load_resource_timing(Path(__file__).resolve().parent / "sim/data/orin_timing.json")

CONFIG = RunConfig(
    experiment=Experiment(
        profile=Profile(
            dram_gib=32,
            static_gib=19.5,  # 按照1.7B模型运行在32GB设备上考虑
            kv_bytes_per_token=112 * 1024,
            # Historical rates for callers selecting the original timing mode.
            prefill_tps=(6000, 6375, 6750, 6750, 6750, 6750, 6750, 6750),
            decode_tps=(36, 72, 80, 88, 96, 104, 112, 120),
            resource_timing=ORIN_TIMING,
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
    ),
    oracle=OracleConfig(rollouts=512, bound="analytic", solve_s=20),
    execution=ExecutionConfig(workers=None),  # 自动选择最多 8 个进程，并限制到 workload 数量
)
