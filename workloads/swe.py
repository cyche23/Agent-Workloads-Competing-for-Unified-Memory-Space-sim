"""Reusable workload definition; runtime scale comes from the system config."""

from pathlib import Path

from sim.config import Sources, TraceGroup, WorkloadConfig

WORKLOAD = WorkloadConfig(
    name="swe",
    sources=Sources(dataset=Path("../trace")),
    groups=(
        TraceGroup("swe", 1, match={"tool_environment_id": "swe-bench-arm64",
                                      "agent_harness_id": "openhands-sdk-43376f1-maxiter40"}),
    ),
    replacement=True,
)
