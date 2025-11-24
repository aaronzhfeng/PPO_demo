"""
Generic CLI for running algorithm demos.

Usage:
    python -m cli.run_demo --algo ppo --iterations 3 --steps 64
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict

from algorithms.ppo.quick_demo import run_quick_demo as run_ppo_demo


RUNNERS: Dict[str, Callable[..., None]] = {
    "ppo": run_ppo_demo,
    # Future entries: "trpo": run_trpo_demo, etc.
}


def main():
    parser = argparse.ArgumentParser(description="Run modular RL demo.")
    parser.add_argument("--algo", type=str, default="ppo", choices=sorted(RUNNERS.keys()))
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--steps", type=int, default=64, help="Steps per rollout")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo")
    args = parser.parse_args()

    runner = RUNNERS[args.algo]
    runner(
        n_iterations=args.iterations,
        n_steps_per_rollout=args.steps,
        log_dir=args.log_dir,
    )


if __name__ == "__main__":
    main()

