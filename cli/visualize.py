"""
CLI helper to route visualization tasks through the new packages.
"""

from __future__ import annotations

import argparse
import os

from visualizers.detailed import DetailedIterationVisualizer, list_iteration_files, load_iteration
from visualizers.summary import IterationSummaryVisualizer, load_iterations


def run_detailed(log_dir: str, iteration: int | None, output_dir: str | None):
    iteration_files = list_iteration_files(log_dir)
    if not iteration_files:
        raise FileNotFoundError(f"No iteration_*.json files found in {log_dir}")

    out_dir = output_dir or os.path.join(log_dir, "visualizations_detailed")

    if iteration is not None:
        match = next((path for (it, path) in iteration_files if it == iteration), None)
        if match is None:
            raise FileNotFoundError(f"iteration_{iteration}.json not found in {log_dir}")
        iteration_data = load_iteration(match)
        DetailedIterationVisualizer(iteration_data, output_dir=out_dir).create_visualization()
    else:
        for _iter, path in iteration_files:
            iteration_data = load_iteration(path)
            DetailedIterationVisualizer(iteration_data, output_dir=out_dir).create_visualization()


def run_summary(log_dir: str, max_iters: int, output_dir: str | None):
    iterations = load_iterations(log_dir, max_iters=max_iters)
    out_dir = output_dir or os.path.join(log_dir, "visualizations_summary")
    IterationSummaryVisualizer(iterations, output_dir=out_dir).create_summary()


def main():
    parser = argparse.ArgumentParser(description="Visualization launcher")
    subparsers = parser.add_subparsers(dest="command", required=True)

    detailed = subparsers.add_parser("detailed", help="Per-iteration visualization")
    detailed.add_argument("--log-dir", type=str, default="logs/quick_demo")
    detailed.add_argument("--iteration", type=int, default=None)
    detailed.add_argument("--output-dir", type=str, default=None)

    summary = subparsers.add_parser("summary", help="Aggregated visualization")
    summary.add_argument("--log-dir", type=str, default="logs/quick_demo")
    summary.add_argument("--max-iters", type=int, default=20)
    summary.add_argument("--output-dir", type=str, default=None)

    args = parser.parse_args()

    if args.command == "detailed":
        run_detailed(args.log_dir, args.iteration, args.output_dir)
    elif args.command == "summary":
        run_summary(args.log_dir, args.max_iters, args.output_dir)
    else:
        parser.error(f"Unknown command {args.command}")


if __name__ == "__main__":
    main()

