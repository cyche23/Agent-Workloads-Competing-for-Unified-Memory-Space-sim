"""Burst candidates restricted to the three selected SWE trajectories."""

from pathlib import Path

from sim.config import Sources, TraceGroup, WorkloadConfig

WORKLOAD = WorkloadConfig(
    name="swe-three-traces",
    sources=Sources(
        dataset=Path("../trace"),
        class_ids=(
            "swe-bench-arm64--openhands-sdk-43376f1-maxiter40--"
            "0f18e44b453d150f8372ad9d34c134a4f59e5e4ca2d01f7734f9f0d10d94802d",
        ),
        trace_ids=(
            "astropy__astropy-14995",
            "pydata__xarray-6721",
            "scikit-learn__scikit-learn-25232",
        ),
    ),
    groups=(TraceGroup("swe", 1),),
    replacement=True,
)
