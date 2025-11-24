"""
Environment factories and wrappers reused across demo algorithms.

Current implementation extracts the MiniGrid setup from the original
`demo_quick_ppo.py` so other algorithms (TRPO, GRPO, etc.) can reuse
the same shaped environment and trajectory tracking without copy/paste.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import gymnasium as gym
import minigrid  # noqa: F401  # ensure MiniGrid envs are registered
import numpy as np
from gymnasium import Env
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper


GridPos = Tuple[int, int]


@dataclass
class EnvConfig:
    """Declarative config for quick grid demos."""

    env_id: str = "MiniGrid-Empty-8x8-v0"
    max_steps: int = 50
    start_pos: GridPos = (1, 1)
    goal_pos: GridPos = (6, 6)
    restrict_actions: bool = True
    reward_shaping: bool = True
    reward_multiplier: float = 5.0
    stuck_penalty_scale: float = 0.3
    move_bonus: float = 0.15
    distance_penalty: float = 0.5
    step_penalty: float = 0.05
    goal_bonus: float = 50.0


class ShapedRewardWrapper(gym.Wrapper):
    """Add distance-based reward shaping for faster learning."""

    def __init__(self, env: Env, goal_pos=(6, 6), config: Optional[EnvConfig] = None):
        super().__init__(env)
        self.goal_pos = np.array(goal_pos, dtype=np.float32)
        self.prev_dist = None
        self.prev_pos = None
        self.stuck_count = 0
        self.config = config or EnvConfig()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        try:
            agent_pos = self.env.unwrapped.agent_pos
            self.prev_dist = float(
                np.linalg.norm(np.array(agent_pos, dtype=np.float32) - self.goal_pos)
            )
            self.prev_pos = tuple(agent_pos)
            self.stuck_count = 0
        except Exception:
            self.prev_dist = 10.0
            self.prev_pos = None
            self.stuck_count = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        try:
            agent_pos = self.env.unwrapped.agent_pos
            curr_pos = tuple(agent_pos)
            curr_dist = float(
                np.linalg.norm(np.array(agent_pos, dtype=np.float32) - self.goal_pos)
            )

            cfg = self.config
            distance_delta = self.prev_dist - curr_dist
            shaped_reward = float(distance_delta * cfg.reward_multiplier)

            if self.prev_pos is not None and curr_pos == self.prev_pos:
                self.stuck_count += 1
                stuck_penalty = 0.5 * (1 + self.stuck_count * cfg.stuck_penalty_scale)
                shaped_reward -= stuck_penalty
            else:
                self.stuck_count = 0
                shaped_reward += cfg.move_bonus

            max_dist = np.sqrt(2 * 8**2)
            normalized_dist = curr_dist / max_dist
            shaped_reward -= normalized_dist * cfg.distance_penalty

            if terminated and reward > 0:
                shaped_reward += cfg.goal_bonus

            shaped_reward -= cfg.step_penalty

            self.prev_dist = curr_dist
            self.prev_pos = curr_pos
        except Exception:
            shaped_reward = reward

        return obs, float(shaped_reward), terminated, truncated, info


class ActionRestrictedWrapper(gym.ActionWrapper):
    """Restrict to only movement actions: turn left, turn right, move forward."""

    def __init__(self, env: Env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(3)

    def action(self, act):
        return act


class PositionTrackingEnv(gym.Env):
    """Environment wrapper to track agent's grid position."""

    def __init__(self, base_env: Env):
        self.base_env = base_env
        self.observation_space = base_env.observation_space
        self.action_space = base_env.action_space
        self.positions: list[Tuple[int, int, int]] = []
        self.actions_taken: list[int] = []

    def start_new_rollout(self):
        self.positions = []
        self.actions_taken = []
        self._record_current_position()

    def _get_unwrapped(self):
        env = self.base_env
        while hasattr(env, "env"):
            env = env.env
        return env

    def _record_current_position(self):
        unwrapped = self._get_unwrapped()
        if hasattr(unwrapped, "agent_pos"):
            pos = unwrapped.agent_pos
            direction = unwrapped.agent_dir
            self.positions.append((int(pos[0]), int(pos[1]), int(direction)))

    def reset(self, **kwargs):
        obs, info = self.base_env.reset(**kwargs)
        self._record_current_position()
        return obs, info

    def step(self, action):
        self.actions_taken.append(int(action))
        obs, reward, terminated, truncated, info = self.base_env.step(action)
        self._record_current_position()
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.base_env.render()

    def close(self):
        return self.base_env.close()


class FixedStartGoalWrapper(gym.Wrapper):
    """Force specific start and goal positions (opposite corners)."""

    def __init__(self, env: Env, start_pos=(1, 1), goal_pos=(6, 6)):
        super().__init__(env)
        self.fixed_start_pos = start_pos
        self.fixed_goal_pos = goal_pos

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.unwrapped.agent_pos = np.array(self.fixed_start_pos)
        self.unwrapped.agent_dir = 0

        goal_x, goal_y = self.fixed_goal_pos
        self.unwrapped.grid.set(goal_x, goal_y, None)
        from minigrid.core.world_object import Goal

        self.unwrapped.put_obj(Goal(), goal_x, goal_y)

        obs = self.unwrapped.gen_obs()
        info["start_pos"] = self.fixed_start_pos
        info["goal_pos"] = self.fixed_goal_pos

        return obs, info


def make_env_with_tracking(config: Optional[EnvConfig] = None):
    """
    Create MiniGrid env with fixed start/goal, action restriction,
    reward shaping, MiniGrid wrappers, and position tracking.
    """

    config = config or EnvConfig()
    base_env = gym.make(config.env_id, render_mode="rgb_array", max_steps=config.max_steps)
    base_env = FixedStartGoalWrapper(base_env, start_pos=config.start_pos, goal_pos=config.goal_pos)

    if config.restrict_actions:
        base_env = ActionRestrictedWrapper(base_env)

    if config.reward_shaping:
        base_env = ShapedRewardWrapper(base_env, goal_pos=config.goal_pos, config=config)

    base_env = RGBImgPartialObsWrapper(base_env)
    base_env = ImgObsWrapper(base_env)

    env = PositionTrackingEnv(base_env)
    return env


__all__ = [
    "EnvConfig",
    "ActionRestrictedWrapper",
    "FixedStartGoalWrapper",
    "PositionTrackingEnv",
    "ShapedRewardWrapper",
    "make_env_with_tracking",
]

