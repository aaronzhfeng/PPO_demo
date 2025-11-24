"""
Quick PPO demo focused on illustrating the training procedure.
Runs only a few iterations to show the algorithm, not to achieve good performance.

This extracts actual agent positions from the grid for visualization.
"""

import os
import json
import numpy as np
import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import torch


class ShapedRewardWrapper(gym.Wrapper):
    """Add distance-based reward shaping for faster learning."""
    
    def __init__(self, env, goal_pos=(6, 6)):
        super().__init__(env)
        self.goal_pos = np.array(goal_pos, dtype=np.float32)
        self.prev_dist = None
        self.prev_pos = None
        self.stuck_count = 0
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Get initial distance - access unwrapped environment safely
        try:
            agent_pos = self.env.unwrapped.agent_pos
            self.prev_dist = float(np.linalg.norm(np.array(agent_pos, dtype=np.float32) - self.goal_pos))
            self.prev_pos = tuple(agent_pos)
            self.stuck_count = 0
        except:
            self.prev_dist = 10.0  # Default distance if can't access
            self.prev_pos = None
            self.stuck_count = 0
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Get current distance and position
        try:
            agent_pos = self.env.unwrapped.agent_pos
            curr_pos = tuple(agent_pos)
            curr_dist = float(np.linalg.norm(np.array(agent_pos, dtype=np.float32) - self.goal_pos))
            
            # VERY STRONG distance-based reward for quick learning
            distance_delta = self.prev_dist - curr_dist
            shaped_reward = float(distance_delta * 5.0)  # 5x multiplier (was 1.0)
            
            # ANTI-STUCK PENALTY: Heavily penalize staying at the same grid position
            if self.prev_pos is not None and curr_pos == self.prev_pos:
                self.stuck_count += 1
                # Escalating penalty: -0.5 for first stuck, then worse
                stuck_penalty = 0.5 * (1 + self.stuck_count * 0.3)
                shaped_reward -= stuck_penalty
            else:
                # Reset counter and give small bonus for moving
                self.stuck_count = 0
                shaped_reward += 0.15  # Bonus for actually changing position
            
            # Strong penalty for distance to encourage quick progress
            max_dist = np.sqrt(2 * 8**2)  # Max possible distance
            normalized_dist = curr_dist / max_dist
            shaped_reward -= normalized_dist * 0.5  # Stronger penalty (was 0.1)
            
            # HUGE bonus for reaching goal
            if terminated and reward > 0:
                shaped_reward += 50.0  # Massive reward (was 10.0)
            
            # Small step penalty to encourage efficiency
            shaped_reward -= 0.05  # Slightly higher (was 0.02)
            
            self.prev_dist = curr_dist
            self.prev_pos = curr_pos
        except:
            shaped_reward = reward  # Fallback to original reward
        
        return obs, float(shaped_reward), terminated, truncated, info


class ActionRestrictedWrapper(gym.ActionWrapper):
    """Restrict to only movement actions: turn left, turn right, move forward."""
    
    def __init__(self, env):
        super().__init__(env)
        # MiniGrid actions: 0=left, 1=right, 2=forward, 3=pickup, 4=drop, 5=toggle, 6=done
        # We only allow 0, 1, 2
        self.action_space = gym.spaces.Discrete(3)
    
    def action(self, act):
        """Map restricted actions (0,1,2) to original actions."""
        return act  # Direct mapping: 0=left, 1=right, 2=forward


class PositionTrackingEnv(gym.Env):
    """Environment wrapper to track agent's grid position."""
    
    def __init__(self, base_env):
        self.base_env = base_env
        self.observation_space = base_env.observation_space
        self.action_space = base_env.action_space
        self.positions = []
        self.actions_taken = []
    
    def start_new_rollout(self):
        """Clear tracked data and record current position for a fresh rollout."""
        self.positions = []
        self.actions_taken = []
        self._record_current_position()
    
    def _get_unwrapped(self):
        env = self.base_env
        while hasattr(env, 'env'):
            env = env.env
        return env
    
    def _record_current_position(self):
        """Append the agent's current grid position if available."""
        unwrapped = self._get_unwrapped()
        if hasattr(unwrapped, 'agent_pos'):
            pos = unwrapped.agent_pos
            direction = unwrapped.agent_dir
            self.positions.append((int(pos[0]), int(pos[1]), int(direction)))
    
    def reset(self, **kwargs):
        obs, info = self.base_env.reset(**kwargs)
        # Capture the fresh start position for the new episode
        self._record_current_position()
        
        return obs, info
    
    def step(self, action):
        self.actions_taken.append(int(action))
        obs, reward, terminated, truncated, info = self.base_env.step(action)
        
        # Record the agent's new position after taking this action
        self._record_current_position()
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        return self.base_env.render()
    
    def close(self):
        return self.base_env.close()


class QuickDemoLogger(BaseCallback):
    """
    Callback that logs just a few iterations with full detail.
    Captures actual grid positions for visualization.
    """
    
    def __init__(self, max_iterations=3, log_dir="logs/quick_demo", verbose=0):
        super().__init__(verbose)
        self.max_iterations = max_iterations
        self.log_dir = log_dir
        self.iteration = 0
        self.logged_data = []
        self.pending_ratio_inputs = None
        os.makedirs(log_dir, exist_ok=True)
        
    def _on_step(self) -> bool:
        """Called at each step. Required by BaseCallback."""
        return True  # Continue training
    
    def _on_rollout_start(self) -> None:
        """Called before rollout collection."""
        # Training for the previous rollout has finished at this point,
        # so finalize any pending ratio computations using the updated policy.
        self._finalize_pending_policy_ratios()

        if self.iteration < self.max_iterations:
            # Access the environment to enable position tracking
            tracking_env = self.training_env.envs[0]
            if hasattr(tracking_env, 'start_new_rollout'):
                tracking_env.start_new_rollout()
            elif hasattr(tracking_env, 'positions'):
                tracking_env.positions = []
                tracking_env.actions_taken = []
        
    def _on_rollout_end(self) -> None:
        """Called after rollout collection, before optimization."""
        
        if self.iteration >= self.max_iterations:
            return  # Stop logging after max_iterations
        
        self.iteration += 1
        
        print(f"\n[Iteration {self.iteration}/{self.max_iterations}] Logging detailed data...")
        
        try:
            self._log_iteration_data()
        except Exception as e:
            print(f"Warning: Could not log data: {e}")
    
    def _log_iteration_data(self):
        """Extract and save detailed iteration data."""
        
        buffer = self.model.rollout_buffer
        
        if not buffer.full and buffer.pos == 0:
            return
        
        # Take all steps (or first N for visualization clarity)
        # Increased from 20 to show more trajectory
        n_steps = min(buffer.buffer_size, buffer.buffer_size)  # Use all available steps
        
        # Get positions from environment if available
        positions = []
        try:
            # Access the tracking environment
            tracking_env = self.training_env.envs[0]
            if hasattr(tracking_env, 'positions') and tracking_env.positions:
                positions = tracking_env.positions[:n_steps+1]
                print(f"  Captured {len(positions)} position(s)")
        except Exception as e:
            print(f"  Warning: Could not retrieve positions: {e}")
        
        # Get data from buffer
        observations = buffer.observations[:n_steps].copy()
        actions = buffer.actions[:n_steps].copy()
        rewards = buffer.rewards[:n_steps].copy()
        values = buffer.values[:n_steps].copy()
        log_probs = buffer.log_probs[:n_steps].copy()
        advantages = buffer.advantages[:n_steps].copy()
        returns = buffer.returns[:n_steps].copy()
        
        # Handle FloatSchedule objects (clip_range, learning_rate can be schedules)
        clip_range_val = self.model.clip_range
        if callable(clip_range_val):
            clip_range_val = clip_range_val(1.0)  # Get value at progress=1
        
        learning_rate_val = self.model.learning_rate
        if callable(learning_rate_val):
            learning_rate_val = learning_rate_val(1.0)
        
        # Try to get goal position from environment
        goal_pos = (6, 6)  # Default
        try:
            env = self.training_env.envs[0]
            if hasattr(env, 'fixed_goal_pos'):
                goal_pos = env.fixed_goal_pos
        except:
            pass
        
        iteration_data = {
            "iteration": self.iteration,
            "n_steps": n_steps,
            "gamma": float(self.model.gamma),
            "gae_lambda": float(self.model.gae_lambda),
            "clip_range": float(clip_range_val),
            "learning_rate": float(learning_rate_val),
            "ent_coef": float(self.model.ent_coef),  # Entropy coefficient for exploration
            "positions": positions,  # (x, y, direction) tuples
            "goal_pos": goal_pos,  # For visualization
            "steps": [],
            "policy_ratios": []  # Filled in after optimizer updates policy
        }
        
        # Log each timestep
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
            
            # Add position if available
            if t < len(positions):
                step_data["position"] = {
                    "x": positions[t][0],
                    "y": positions[t][1],
                    "direction": positions[t][2]
                }
            
            # Compute TD error
            if t < n_steps - 1:
                next_value = float(values[t + 1, 0])
            else:
                next_value = 0.0
            
            delta_t = step_data["reward"] + self.model.gamma * next_value - step_data["value"]
            step_data["td_error"] = float(delta_t)
            
            iteration_data["steps"].append(step_data)
        
        # Save to file
        log_file = os.path.join(self.log_dir, f"iteration_{self.iteration}.json")
        with open(log_file, 'w') as f:
            json.dump(iteration_data, f, indent=2)
        
        self.logged_data.append(iteration_data)
        print(f"✓ Saved iteration {self.iteration} data to: {log_file}")
        
        # Store rollout data so we can compute policy ratios AFTER optimization.
        self.pending_ratio_inputs = {
            "observations": observations,
            "actions": actions,
            "old_log_probs": log_probs,
            "iteration_data": iteration_data,
            "log_file": log_file,
        }
        
        # Stop training after max_iterations
        if self.iteration >= self.max_iterations:
            print(f"\n✓ Reached {self.max_iterations} iterations. Stopping training.")
            return False  # Stop training
        
        return True
    
    def _compute_policy_ratios(self, observations, actions, old_log_probs):
        """Compute policy ratios to show clipping."""
        try:
            # Convert to tensors and ensure correct shape
            # observations shape: [n_steps, *obs_shape] but might have extra dims
            obs_tensor = torch.as_tensor(observations).to(self.model.device)
            
            # Remove any singleton dimensions that might cause issues
            if obs_tensor.dim() == 5 and obs_tensor.shape[1] == 1:
                # Shape is [n_steps, 1, C, H, W] - squeeze out the 1
                obs_tensor = obs_tensor.squeeze(1)
            
            actions_tensor = torch.as_tensor(actions).to(self.model.device).flatten()
            
            with torch.no_grad():
                _, new_log_probs, _ = self.model.policy.evaluate_actions(
                    obs_tensor, actions_tensor
                )
            
            old_log_probs_tensor = torch.as_tensor(old_log_probs).to(self.model.device).flatten()
            ratios = torch.exp(new_log_probs - old_log_probs_tensor)
            
            # Handle FloatSchedule for clip_range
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
                for r, rc in zip(ratios.cpu().numpy().flatten(), 
                                ratios_clipped.cpu().numpy().flatten())
            ]
        except Exception as e:
            print(f"Warning: Could not compute ratios: {e}")
            return []

    def _finalize_pending_policy_ratios(self):
        """Compute policy ratios using the updated policy after optimization."""
        if not self.pending_ratio_inputs:
            return
        
        data = self.pending_ratio_inputs
        ratios = self._compute_policy_ratios(
            data["observations"], data["actions"], data["old_log_probs"]
        )
        
        iteration_data = data["iteration_data"]
        iteration_data["policy_ratios"] = ratios
        
        # Rewrite JSON with updated ratios so visualization picks them up.
        with open(data["log_file"], 'w') as f:
            json.dump(iteration_data, f, indent=2)
        
        self.pending_ratio_inputs = None

    def _on_training_end(self) -> None:
        """Called when training finishes to flush pending ratio computation."""
        self._finalize_pending_policy_ratios()


class FixedStartGoalWrapper(gym.Wrapper):
    """Force specific start and goal positions (opposite corners)."""
    
    def __init__(self, env, start_pos=(1, 1), goal_pos=(6, 6)):
        super().__init__(env)
        self.fixed_start_pos = start_pos
        self.fixed_goal_pos = goal_pos
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Override agent position
        self.unwrapped.agent_pos = np.array(self.fixed_start_pos)
        self.unwrapped.agent_dir = 0  # Face right
        
        # Override goal position
        goal_x, goal_y = self.fixed_goal_pos
        self.unwrapped.grid.set(goal_x, goal_y, None)  # Clear current goal
        from minigrid.core.world_object import Goal
        self.unwrapped.put_obj(Goal(), goal_x, goal_y)
        
        # Regenerate observation
        obs = self.unwrapped.gen_obs()
        info['start_pos'] = self.fixed_start_pos
        info['goal_pos'] = self.fixed_goal_pos
        
        return obs, info


def make_env_with_tracking():
    """Create environment with fixed start/goal, action restriction, and strong rewards."""
    # Create base environment
    base_env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array", max_steps=50)
    
    # Fix start and goal at opposite corners
    base_env = FixedStartGoalWrapper(base_env, start_pos=(1, 1), goal_pos=(6, 6))
    
    # RESTRICT to only movement actions (removes pickup/drop/toggle/done)
    base_env = ActionRestrictedWrapper(base_env)
    
    # Add VERY STRONG reward shaping for quick learning
    base_env = ShapedRewardWrapper(base_env, goal_pos=(6, 6))
    
    # Apply standard wrappers
    base_env = RGBImgPartialObsWrapper(base_env)
    base_env = ImgObsWrapper(base_env)
    
    # Then wrap with position tracking
    env = PositionTrackingEnv(base_env)
    
    return env


def run_quick_demo(
    n_iterations=3,
    n_steps_per_rollout=64,
    log_dir="logs/quick_demo"
):
    """
    Run a quick PPO demo with only a few iterations.
    
    Args:
        n_iterations: Number of PPO iterations to run (default: 3)
        n_steps_per_rollout: Steps per rollout (default: 64)
        log_dir: Where to save logs
    """
    
    print("=" * 60)
    print("QUICK PPO DEMO - For Educational Illustration")
    print("=" * 60)
    print(f"This will run only {n_iterations} PPO iterations")
    print("to demonstrate the algorithm, not to train a good agent.")
    print()
    print(f"Steps per rollout: {n_steps_per_rollout}")
    print(f"Log directory: {log_dir}")
    print("=" * 60)
    
    # Create environment
    vec_env = DummyVecEnv([make_env_with_tracking])
    
    # Create PPO optimized for FAST learning to reach goal
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        n_steps=n_steps_per_rollout,
        batch_size=16,
        n_epochs=15,  # Extra epochs encourage larger updates (more clipping)
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-3,  # Higher learning rate so π_new moves far from π_old
        clip_range=0.15,
        ent_coef=0.01,  # Lower entropy bonus keeps updates focused (less dithering)
        vf_coef=0.5,
        verbose=1,
    )
    
    # Create logger
    logger = QuickDemoLogger(
        max_iterations=n_iterations,
        log_dir=log_dir,
        verbose=1
    )
    
    # Run for exactly n_iterations
    # Each iteration = n_steps_per_rollout steps
    total_timesteps = n_iterations * n_steps_per_rollout * 2  # Some buffer
    
    print("\nStarting quick demo training...\n")
    model.learn(total_timesteps=total_timesteps, callback=logger)
    
    vec_env.close()
    
    print("\n" + "=" * 60)
    print("QUICK DEMO COMPLETE!")
    print("=" * 60)
    print(f"\nLogged {len(logger.logged_data)} iterations to: {log_dir}")
    print("\nNext step: Visualize the data")
    print(f"  python visualize_grid_demo.py --log-dir {log_dir}")
    print("=" * 60)
    
    return logger.logged_data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Quick PPO demo for educational purposes"
    )
    parser.add_argument("--iterations", type=int, default=3,
                        help="Number of PPO iterations (default: 3)")
    parser.add_argument("--steps", type=int, default=64,
                        help="Steps per rollout (default: 64)")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo",
                        help="Log directory")
    
    args = parser.parse_args()
    
    run_quick_demo(
        n_iterations=args.iterations,
        n_steps_per_rollout=args.steps,
        log_dir=args.log_dir
    )
