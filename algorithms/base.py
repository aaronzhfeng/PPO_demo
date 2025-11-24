"""
Base classes for modular RL demo runners.

The intent is to let each algorithm (PPO, TRPO, GRPO, DPO, ...)
subclass a lightweight runner that knows how to:
  * build environments using shared factories,
  * construct models,
  * register logging/visualization callbacks,
  * expose a uniform CLI/API (`run()`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

from stable_baselines3.common.vec_env import DummyVecEnv

from envs.base_env import EnvConfig, make_env_with_tracking


@dataclass
class DemoConfig:
    """Generic configuration shared across demos."""

    env: EnvConfig = field(default_factory=EnvConfig)
    iterations: int = 3
    steps_per_rollout: int = 64
    log_dir: str = "logs/quick_demo"


class BaseDemoRunner:
    """
    Abstracts the lifecycle of "quick demo" trainings:
    setup → train for N iterations → cleanup.
    """

    algo_name = "base"

    def __init__(self, config: Optional[DemoConfig] = None):
        self.config = config or DemoConfig()
        self.vec_env = None

    # -- Hooks for subclasses -------------------------------------------------
    def build_env(self):
        return DummyVecEnv([lambda: make_env_with_tracking(self.config.env)])

    def build_model(self):
        raise NotImplementedError("Subclasses must provide a model.")

    def build_callbacks(self) -> Iterable:
        return []

    def total_timesteps(self):
        return self.config.iterations * self.config.steps_per_rollout * 2

    # -- Public entrypoint ----------------------------------------------------
    def run(self):
        self.vec_env = self.build_env()
        model = self.build_model()
        callbacks = self.build_callbacks()
        print(f"\n[{self.algo_name.upper()}] Starting demo training...\n")
        model.learn(total_timesteps=self.total_timesteps(), callback=list(callbacks))
        self.vec_env.close()
        return model


__all__ = ["DemoConfig", "BaseDemoRunner"]

