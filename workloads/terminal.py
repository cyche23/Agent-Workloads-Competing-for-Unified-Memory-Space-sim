"""Reusable workload definition; runtime scale comes from the system config."""

from pathlib import Path

from sim.config import Sources, TraceGroup, WorkloadConfig

WORKLOAD = WorkloadConfig(
    name="terminal",
    sources=Sources(dataset=Path("../trace")),
    groups=(
        TraceGroup("terminal", 1, match={"tool_environment_id": "terminal-bench-arm64"}),
    ),
    replacement=True,
)
