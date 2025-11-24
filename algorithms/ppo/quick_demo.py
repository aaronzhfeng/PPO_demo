"""
PPO quick demo runner built on the modular infrastructure.

This keeps the previously working `run_quick_demo` API so existing
scripts/commands continue to function, while making it easy to add
new algorithms that share the same environment + logger stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from stable_baselines3 import PPO

from algorithms.base import BaseDemoRunner, DemoConfig
from envs.base_env import EnvConfig
from loggers.quick_demo_logger import QuickDemoLogger


@dataclass
class PPOHyperParams:
    policy: str = "CnnPolicy"
    n_steps: int = 64
    batch_size: int = 16
    n_epochs: int = 15
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-3
    clip_range: float = 0.15
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    verbose: int = 1


@dataclass
class PPOQuickDemoConfig(DemoConfig):
    """Compose generic demo config with PPO-specific params."""

    env: EnvConfig = field(default_factory=EnvConfig)
    iterations: int = 3
    steps_per_rollout: int = 64
    log_dir: str = "logs/quick_demo"
    hyperparams: PPOHyperParams = field(default_factory=PPOHyperParams)


class PPOQuickDemo(BaseDemoRunner):
    algo_name = "ppo"

    def __init__(self, config: Optional[PPOQuickDemoConfig] = None):
        super().__init__(config=config or PPOQuickDemoConfig())

    @property
    def cfg(self) -> PPOQuickDemoConfig:
        return self.config  # type: ignore[return-value]

    def build_model(self):
        hp = self.cfg.hyperparams
        return PPO(
            policy=hp.policy,
            env=self.vec_env,
            n_steps=self.cfg.steps_per_rollout,
            batch_size=hp.batch_size,
            n_epochs=hp.n_epochs,
            gamma=hp.gamma,
            gae_lambda=hp.gae_lambda,
            learning_rate=hp.learning_rate,
            clip_range=hp.clip_range,
            ent_coef=hp.ent_coef,
            vf_coef=hp.vf_coef,
            verbose=hp.verbose,
        )

    def build_callbacks(self):
        return [
            QuickDemoLogger(
                max_iterations=self.cfg.iterations,
                log_dir=self.cfg.log_dir,
                verbose=1,
            )
        ]

    def total_timesteps(self):
        return self.cfg.iterations * self.cfg.steps_per_rollout * 2


def run_quick_demo(
    n_iterations=3,
    n_steps_per_rollout=64,
    log_dir="logs/quick_demo",
):
    config = PPOQuickDemoConfig(
        iterations=n_iterations,
        steps_per_rollout=n_steps_per_rollout,
        log_dir=log_dir,
    )

    print("=" * 60)
    print("QUICK PPO DEMO - For Educational Illustration")
    print("=" * 60)
    print(f"This will run only {n_iterations} PPO iterations")
    print("to demonstrate the algorithm, not to train a good agent.")
    print()
    print(f"Steps per rollout: {n_steps_per_rollout}")
    print(f"Log directory: {log_dir}")
    print("=" * 60)

    demo = PPOQuickDemo(config=config)
    demo.run()

    print("\n" + "=" * 60)
    print("QUICK DEMO COMPLETE!")
    print("=" * 60)
    print(f"\nNext step: Visualize the data")
    print(f"  python visualize_grid_demo.py --log-dir {log_dir}")
    print("=" * 60)


__all__ = ["run_quick_demo", "PPOQuickDemo", "PPOQuickDemoConfig", "PPOHyperParams"]

