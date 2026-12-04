import argparse
import os
import runpy
from pathlib import Path

from .config import Experiment
from .experiment import run_experiment
from .latency_plot import plot_latency
from .memory_plot import plot_memory
from .offline_experiment import OfflineOptions


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay agent traces under a DRAM budget.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="run the matched experiment matrix")
    run.add_argument("--config", type=Path, required=True, help="Python script exposing CONFIG")
    run.add_argument("--out", type=Path, required=True, help="new run directory")
    run.add_argument(
        "--quick", action="store_true", help="run only burst at every configured concurrency with the first seed",
    )
    run.add_argument("--offline-oracle", action="store_true", help="run the paired whole-trace oracle matrix")
    run.add_argument("--oracle-rollouts", type=int, help="complete rollouts per oracle arm and workload (default 512)")
    run.add_argument("--oracle-bound", choices=("cp-sat", "analytic"), help="latency bound method (default cp-sat)")
    run.add_argument("--oracle-solve-s", type=float, help="CP-SAT seconds per workload (default 20)")
    run.add_argument("--oracle-workers", type=int, help="parallel offline workloads (default up to 8)")
    plot = subcommands.add_parser("plot-memory", help="render memory timelines from an existing run")
    plot.add_argument("--run", type=Path, required=True, help="run directory containing events.jsonl.gz")
    plot.add_argument("--case", action="append", required=True, help="case ID to plot (repeatable)")
    plot.add_argument("--out", type=Path, required=True, help="new plot directory")
    plot.add_argument("--resident-only", action="store_true", help="plot physical memory from a legacy log")
    latency = subcommands.add_parser("plot-latency", help="compare mean trace end-to-end latency by strategy")
    latency.add_argument("--run", type=Path, action="append", required=True,
                         help="run directory containing agents.csv (repeat for matched samples)")
    latency.add_argument("--out", type=Path, required=True, help="new plot directory")
    args = parser.parse_args()
    try:
        if args.command == "plot-memory":
            plot_memory(args.run, args.case, args.out, args.resident_only)
            return
        if args.command == "plot-latency":
            plot_latency(args.run, args.out)
            return
        config = runpy.run_path(str(args.config)).get("CONFIG")
        if not isinstance(config, Experiment):
            raise ValueError("the config script must define CONFIG as an Experiment")
        settings = {name: getattr(args, f"oracle_{name}") for name in ("rollouts", "bound", "solve_s", "workers")}
        options = {name: value for name, value in settings.items() if value is not None}
        if options and not args.offline_oracle:
            raise ValueError("oracle options require --offline-oracle")
        options.setdefault("workers", min(8, os.cpu_count() or 1))
        run_experiment(config, args.config, args.out, args.quick,
                       offline=OfflineOptions(**options) if args.offline_oracle else None)
    except (OSError, ValueError) as error:
        parser.exit(2, f"sim: {error}\n")


if __name__ == "__main__":
    main()
