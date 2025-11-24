"""
Backwards-compatible wrapper that points to `visualizers.detailed`.
"""

import os

from visualizers.detailed import DetailedIterationVisualizer, list_iteration_files, load_iteration


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Detailed PPO iteration visualization")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo", help="Directory with iteration_*.json files")
    parser.add_argument("--iteration", type=int, default=None, help="Iteration number to visualize (all if omitted)")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override for output directory")
    args = parser.parse_args()

    iteration_files = list_iteration_files(args.log_dir)
    if not iteration_files:
        raise FileNotFoundError(f"No iteration_*.json files found in {args.log_dir}")

    output_dir = args.output_dir or os.path.join(args.log_dir, "visualizations_detailed")

    if args.iteration is not None:
        match = next((path for (it, path) in iteration_files if it == args.iteration), None)
        if match is None:
            raise FileNotFoundError(f"iteration_{args.iteration}.json not found in {args.log_dir}")
        iteration_data = load_iteration(match)
        viz = DetailedIterationVisualizer(iteration_data, output_dir=output_dir)
        viz.create_visualization()
    else:
        for iteration, path in iteration_files:
            iteration_data = load_iteration(path)
            viz = DetailedIterationVisualizer(iteration_data, output_dir=output_dir)
            viz.create_visualization()


if __name__ == "__main__":
    main()
