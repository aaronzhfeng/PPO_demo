"""
Thin wrapper around the modular PPO quick demo implementation.

The original fully inlined script now lives in:
  - envs/base_env.py          (wrappers / env factory)
  - loggers/quick_demo_logger.py
  - algorithms/ppo/quick_demo.py

`legacy/original_scripts/demo_quick_ppo.py` contains the pre-refactor code for
reference if regressions appear.
"""

from algorithms.ppo.quick_demo import run_quick_demo


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Quick PPO demo for educational purposes")
    parser.add_argument("--iterations", type=int, default=3, help="Number of PPO iterations (default: 3)")
    parser.add_argument("--steps", type=int, default=64, help="Steps per rollout (default: 64)")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo", help="Log directory")
    args = parser.parse_args()

    run_quick_demo(
        n_iterations=args.iterations,
        n_steps_per_rollout=args.steps,
        log_dir=args.log_dir,
    )


if __name__ == "__main__":
    main()
