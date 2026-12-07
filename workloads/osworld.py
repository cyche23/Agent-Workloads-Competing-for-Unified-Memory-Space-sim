"""Reusable workload definition; runtime scale comes from the system config."""

from pathlib import Path

from sim.config import Sources, TraceGroup, WorkloadConfig

WORKLOAD = WorkloadConfig(
    name="osworld",
    sources=Sources(dataset=Path("../trace")),
    groups=(
        TraceGroup("osworld", 1, match={"tool_environment_id": "osworld-arm64"}),
    ),
    replacement=True,
)
