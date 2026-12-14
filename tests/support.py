"""Shared deterministic profiles and experiment fixtures."""

from pathlib import Path

from sim.config import Experiment, GIB, Profile
from sim.timing import DecodeBand, ModelGeometry, ResourceTiming

ROOT = Path(__file__).resolve().parents[1]


def resource_timing(*, dense_s_per_token=0.1, weight_s=1.0):
    model = ModelGeometry(weight_bytes=10, dense_parameters=1,
                          attention_flops_per_pair=1, query_tile_tokens=1)
    band = DecodeBand(weight_bytes_per_s=model.weight_bytes / weight_s,
                      kv_bytes_per_s=10**12, kv_knee_bytes=10**12)
    return ResourceTiming(
        calibration_id="synthetic-test-resource", calibration_accepted=True,
        reference_model=model, reference_kv_bytes_per_token=1,
        prefill_overhead_s=0, dense_flops_per_s=2 / dense_s_per_token,
        causal_s_per_flop=0, prefix_first_s_per_token=0,
        prefix_extra_s_per_token=0, final_s_per_request=0,
        decode_bands=(band, band, band),
    )


def replay_profile(capacity=256, **overrides):
    return Profile(**(dict(
        dram_gib=capacity / GIB, static_gib=0, kv_bytes_per_token=1,
        resource_timing=resource_timing(weight_s=0.1), max_batch=3, prefill_chunk_tokens=4,
        kv_evict_s=0.2, tool_save_s=0.25, tool_write_s=0.3, tool_release_s=0.2,
        tool_read_s=0.5, tool_restore_s=2, tool_restore_peak_mib=0, prefix_fraction=1,
    ) | overrides))


def memory_profile(capacity=200, **overrides):
    """Two-member batches with visible eviction and checkpoint delays."""
    return replay_profile(capacity, **(dict(
        resource_timing=resource_timing(), max_batch=2, prefill_chunk_tokens=1024,
    ) | overrides))


def serial_profile(capacity, **overrides):
    """Single-member batches with one-second token costs and no recovery delays."""
    return replay_profile(capacity, **(dict(
        resource_timing=resource_timing(dense_s_per_token=1), max_batch=1, prefill_chunk_tokens=64,
        kv_evict_s=0, tool_save_s=0, tool_write_s=0, tool_release_s=0,
        tool_read_s=0, tool_restore_s=0,
    ) | overrides))


def experiment():
    return Experiment(
        serial_profile(4), concurrency=(2,), inference_splits=(50, 75), seeds=(0, 1),
    )
