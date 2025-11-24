"""
Reusable rollout logger originally implemented in `demo_quick_ppo.py`.

The goal is to decouple PPO-specific training loops from the logging/
visualization contract so other algorithms can log the same structured
data without duplicating callback code.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback


class QuickDemoLogger(BaseCallback):
    """
    Callback that logs a handful of iterations with full detail.
    Captures grid positions for downstream visualizations.
    """

    def __init__(self, max_iterations=3, log_dir="logs/quick_demo", verbose=0):
        super().__init__(verbose)
        self.max_iterations = max_iterations
        self.log_dir = log_dir
        self.iteration = 0
        self.logged_data = []
        self.pending_ratio_inputs: Optional[Dict[str, Any]] = None
        os.makedirs(log_dir, exist_ok=True)

    # SB3 callback hooks -------------------------------------------------
    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        self._finalize_pending_policy_ratios()

        if self.iteration < self.max_iterations:
            tracking_env = self.training_env.envs[0]
            if hasattr(tracking_env, "start_new_rollout"):
                tracking_env.start_new_rollout()
            elif hasattr(tracking_env, "positions"):
                tracking_env.positions = []
                tracking_env.actions_taken = []

    def _on_rollout_end(self) -> None:
        if self.iteration >= self.max_iterations:
            return

        self.iteration += 1
        print(f"\n[Iteration {self.iteration}/{self.max_iterations}] Logging detailed data...")
        try:
            self._log_iteration_data()
        except Exception as exc:
            print(f"Warning: Could not log data: {exc}")

    def _on_training_end(self) -> None:
        self._finalize_pending_policy_ratios()

    # Internal helpers ---------------------------------------------------
    def _log_iteration_data(self):
        buffer = self.model.rollout_buffer

        if not buffer.full and buffer.pos == 0:
            return

        n_steps = buffer.buffer_size

        positions = []
        try:
            tracking_env = self.training_env.envs[0]
            if hasattr(tracking_env, "positions") and tracking_env.positions:
                positions = tracking_env.positions[: n_steps + 1]
                print(f"  Captured {len(positions)} position(s)")
        except Exception as exc:
            print(f"  Warning: Could not retrieve positions: {exc}")

        observations = buffer.observations[:n_steps].copy()
        actions = buffer.actions[:n_steps].copy()
        rewards = buffer.rewards[:n_steps].copy()
        values = buffer.values[:n_steps].copy()
        log_probs = buffer.log_probs[:n_steps].copy()
        advantages = buffer.advantages[:n_steps].copy()
        returns = buffer.returns[:n_steps].copy()

        clip_range_val = self.model.clip_range
        if callable(clip_range_val):
            clip_range_val = clip_range_val(1.0)

        learning_rate_val = self.model.learning_rate
        if callable(learning_rate_val):
            learning_rate_val = learning_rate_val(1.0)

        goal_pos = (6, 6)
        try:
            env = self.training_env.envs[0]
            if hasattr(env, "fixed_goal_pos"):
                goal_pos = env.fixed_goal_pos
        except Exception:
            pass

        iteration_data = {
            "iteration": self.iteration,
            "n_steps": n_steps,
            "gamma": float(self.model.gamma),
            "gae_lambda": float(self.model.gae_lambda),
            "clip_range": float(clip_range_val),
            "learning_rate": float(learning_rate_val),
            "ent_coef": float(self.model.ent_coef),
            "positions": positions,
            "goal_pos": goal_pos,
            "steps": [],
            "policy_ratios": [],
        }

        for t in range(n_steps):
            step_data = {
                "t": int(t),
                "action": int(actions[t, 0]),
                "reward": float(rewards[t, 0]),
                "value": float(values[t, 0]),
                "log_prob_old": float(log_probs[t, 0]),
                "advantage": float(advantages[t, 0]) if advantages is not None else 0.0,
                "return": float(returns[t, 0]) if returns is not None else 0.0,
            }

            if t < len(positions):
                step_data["position"] = {
                    "x": positions[t][0],
                    "y": positions[t][1],
                    "direction": positions[t][2],
                }

            next_value = float(values[t + 1, 0]) if t < n_steps - 1 else 0.0
            delta_t = step_data["reward"] + self.model.gamma * next_value - step_data["value"]
            step_data["td_error"] = float(delta_t)

            iteration_data["steps"].append(step_data)

        log_file = os.path.join(self.log_dir, f"iteration_{self.iteration}.json")
        with open(log_file, "w") as f:
            json.dump(iteration_data, f, indent=2)

        self.logged_data.append(iteration_data)
        print(f"✓ Saved iteration {self.iteration} data to: {log_file}")

        self.pending_ratio_inputs = {
            "observations": observations,
            "actions": actions,
            "old_log_probs": log_probs,
            "iteration_data": iteration_data,
            "log_file": log_file,
        }

        if self.iteration >= self.max_iterations:
            print(f"\n✓ Reached {self.max_iterations} iterations. Stopping training.")
            return False

        return True

    def _compute_policy_ratios(self, observations, actions, old_log_probs):
        try:
            obs_tensor = torch.as_tensor(observations).to(self.model.device)
            if obs_tensor.dim() == 5 and obs_tensor.shape[1] == 1:
                obs_tensor = obs_tensor.squeeze(1)

            actions_tensor = torch.as_tensor(actions).to(self.model.device).flatten()

            with torch.no_grad():
                _, new_log_probs, _ = self.model.policy.evaluate_actions(
                    obs_tensor, actions_tensor
                )

            old_log_probs_tensor = torch.as_tensor(old_log_probs).to(self.model.device).flatten()
            ratios = torch.exp(new_log_probs - old_log_probs_tensor)

            clip_range = self.model.clip_range
            if callable(clip_range):
                clip_range = clip_range(1.0)
            ratios_clipped = torch.clamp(ratios, 1 - clip_range, 1 + clip_range)

            return [
                {
                    "ratio": float(r),
                    "ratio_clipped": float(rc),
                    "is_clipped": abs(float(r) - float(rc)) > 1e-6,
                }
                for r, rc in zip(ratios.cpu().numpy().flatten(), ratios_clipped.cpu().numpy().flatten())
            ]
        except Exception as exc:
            print(f"Warning: Could not compute ratios: {exc}")
            return []

    def _finalize_pending_policy_ratios(self):
        if not self.pending_ratio_inputs:
            return

        data = self.pending_ratio_inputs
        ratios = self._compute_policy_ratios(
            data["observations"], data["actions"], data["old_log_probs"]
        )

        iteration_data = data["iteration_data"]
        iteration_data["policy_ratios"] = ratios

        with open(data["log_file"], "w") as f:
            json.dump(iteration_data, f, indent=2)

        self.pending_ratio_inputs = None


__all__ = ["QuickDemoLogger"]

