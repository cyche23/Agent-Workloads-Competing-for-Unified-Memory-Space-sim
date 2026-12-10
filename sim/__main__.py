import argparse
from pathlib import Path

from .config import load_config, load_workload
from .experiment import run_experiment
from .latency_plot import plot_latency
from .memory_plot import plot_memory
from .throughput_plot import plot_throughput


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay agent traces under a DRAM budget.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="run the matched experiment matrix")
    run.add_argument("--config", type=Path, required=True, help="Python script exposing CONFIG")
    run.add_argument("--workload", type=Path, required=True, help="Python script exposing WORKLOAD")
    run.add_argument("--out", type=Path, required=True, help="new run directory")
    run.add_argument("--dry-run", action="store_true", help="save sampled inputs and plan without simulation")
    run.add_argument(
        "--quick", action="store_true", help="run burst with the first seed only and skip full-matrix acceptance",
    )
    plot = subcommands.add_parser("plot-memory", help="render memory timelines from an existing run")
    plot.add_argument("--run", type=Path, required=True, help="run directory containing events.jsonl.gz")
    plot.add_argument("--case", action="append", required=True, help="case ID to plot (repeatable)")
    plot.add_argument("--out", type=Path, required=True, help="new plot directory")
    plot.add_argument("--resident-only", action="store_true", help="plot physical memory from a legacy log")
    latency = subcommands.add_parser("plot-latency", help="compare mean trace end-to-end latency by strategy")
    latency.add_argument("--run", type=Path, action="append", required=True,
                         help="run directory containing agents.csv (repeat for matched samples)")
    latency.add_argument("--out", type=Path, required=True, help="new plot directory")
    throughput = subcommands.add_parser("plot-throughput", help="compare inference and tool round throughput")
    throughput.add_argument("--run", type=Path, action="append", required=True,
                            help="run directory containing runs.csv and events.jsonl.gz (repeatable)")
    throughput.add_argument("--out", type=Path, required=True, help="new plot directory")
    args = parser.parse_args()
    try:
        if args.command == "plot-memory":
            plot_memory(args.run, args.case, args.out, args.resident_only)
            return
        if args.command == "plot-latency":
            plot_latency(args.run, args.out)
            return
        if args.command == "plot-throughput":
            plot_throughput(args.run, args.out)
            return
        run_experiment(load_config(args.config), args.config, args.out, args.quick,
                       workload=load_workload(args.workload), workload_file=args.workload, dry_run=args.dry_run)
    except (OSError, ValueError) as error:
        parser.exit(2, f"sim: {error}\n")


if __name__ == "__main__":
    main()
