"""
Wrapper that delegates to `visualizers.summary.IterationSummaryVisualizer`.
"""

import os

from visualizers.summary import IterationSummaryVisualizer, load_iterations


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Summarize PPO iterations across time.")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo", help="Directory with iteration_*.json files")
    parser.add_argument("--max-iters", type=int, default=20, help="Number of iterations to include (sorted order)")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override for output directory")
    args = parser.parse_args()

    iterations = load_iterations(args.log_dir, max_iters=args.max_iters)
    output_dir = args.output_dir or os.path.join(args.log_dir, "visualizations_summary")
    viz = IterationSummaryVisualizer(iterations, output_dir=output_dir)
    viz.create_summary()


if __name__ == "__main__":
    main()
