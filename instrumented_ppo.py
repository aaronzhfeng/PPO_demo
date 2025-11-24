"""
Instrumented PPO implementation for educational visualization.
Based on guide_2.md - Logs trajectory data for multi-panel animations.

This script trains PPO while logging detailed information about:
- State-action trajectories
- TD errors (delta_t)
- GAE advantages
- Policy ratios and clipping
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


class TrajectoryLogger(BaseCallback):
    """
    Callback to log detailed trajectory information during PPO training.
    Captures data needed for the multi-panel visualization in guide_2.
    """
    
    def __init__(self, log_freq=5, log_dir="logs", verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq  # Log every N iterations
        self.log_dir = log_dir
        self.iteration = 0
        self.logged_iterations = []
        os.makedirs(log_dir, exist_ok=True)
        
    def _on_rollout_end(self) -> None:
        """Called at the end of each rollout (before optimization)."""
        self.iteration += 1
        
        # Log every log_freq iterations
        if self.iteration % self.log_freq == 0:
            self._log_trajectory_data()
    
    def _log_trajectory_data(self):
        """Extract and save detailed trajectory information."""
        
        print(f"\n[Iteration {self.iteration}] Logging trajectory data...")
        
        # Access the rollout buffer
        buffer = self.model.rollout_buffer
        
        if not buffer.full and buffer.pos == 0:
            return  # No data yet
        
        # Get data from buffer
        # Note: SB3 stores data in a specific format
        try:
            observations = buffer.observations.copy()
            actions = buffer.actions.copy()
            rewards = buffer.rewards.copy()
            dones = buffer.episode_starts.copy()
            values = buffer.values.copy()
            log_probs = buffer.log_probs.copy()
            advantages = buffer.advantages.copy()
            returns = buffer.returns.copy()
            
            # Take a subset for visualization (first episode or first N steps)
            n_steps = min(50, buffer.buffer_size)  # Limit to 50 steps for clarity
            
            # Compute additional metrics for visualization
            trajectory_data = {
                "iteration": self.iteration,
                "n_steps": n_steps,
                "gamma": self.model.gamma,
                "gae_lambda": self.model.gae_lambda,
                "clip_range": self.model.clip_range,
                "steps": []
            }
            
            # Log each timestep
            for t in range(n_steps):
                step_data = {
                    "t": int(t),
                    "reward": float(rewards[t, 0]),
                    "value": float(values[t, 0]),
                    "log_prob_old": float(log_probs[t, 0]),
                    "advantage": float(advantages[t, 0]) if advantages is not None else 0.0,
                    "return": float(returns[t, 0]) if returns is not None else 0.0,
                    "done": bool(dones[t, 0]),
                    "action": int(actions[t, 0]),
                }
                
                # Compute TD error (delta_t)
                if t < n_steps - 1:
                    next_value = float(values[t + 1, 0])
                else:
                    next_value = 0.0
                
                delta_t = step_data["reward"] + self.model.gamma * next_value - step_data["value"]
                step_data["td_error"] = float(delta_t)
                
                trajectory_data["steps"].append(step_data)
            
            # Compute policy ratios (requires re-evaluating the policy)
            trajectory_data["policy_ratios"] = self._compute_policy_ratios(
                observations[:n_steps],
                actions[:n_steps],
                log_probs[:n_steps]
            )
            
            # Save to file
            log_file = os.path.join(self.log_dir, f"trajectory_iter_{self.iteration}.json")
            with open(log_file, 'w') as f:
                json.dump(trajectory_data, f, indent=2)
            
            print(f"✓ Saved trajectory data to: {log_file}")
            self.logged_iterations.append(self.iteration)
            
        except Exception as e:
            print(f"Warning: Could not log trajectory data: {e}")
    
    def _compute_policy_ratios(self, observations, actions, old_log_probs):
        """
        Compute policy ratios: r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
        This shows how much the policy has changed.
        """
        
        try:
            # Convert to tensors
            obs_tensor = torch.as_tensor(observations).to(self.model.device)
            actions_tensor = torch.as_tensor(actions).to(self.model.device)
            
            # Get current log probabilities
            with torch.no_grad():
                _, new_log_probs, _ = self.model.policy.evaluate_actions(
                    obs_tensor, actions_tensor
                )
            
            # Compute ratios
            old_log_probs_tensor = torch.as_tensor(old_log_probs).to(self.model.device)
            ratios = torch.exp(new_log_probs - old_log_probs_tensor)
            
            # Apply clipping
            clip_range = self.model.clip_range
            ratios_clipped = torch.clamp(ratios, 1 - clip_range, 1 + clip_range)
            
            ratios_list = [
                {
                    "ratio": float(r),
                    "ratio_clipped": float(rc),
                    "is_clipped": float(r) != float(rc),
                }
                for r, rc in zip(ratios.cpu().numpy().flatten(), 
                                ratios_clipped.cpu().numpy().flatten())
            ]
            
            return ratios_list
            
        except Exception as e:
            print(f"Warning: Could not compute policy ratios: {e}")
            return []
    
    def _on_training_end(self) -> None:
        """Save summary of all logged iterations."""
        summary = {
            "total_iterations": self.iteration,
            "logged_iterations": self.logged_iterations,
            "log_dir": self.log_dir,
        }
        
        summary_file = os.path.join(self.log_dir, "summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Training complete. Logged {len(self.logged_iterations)} iterations.")
        print(f"✓ Summary saved to: {summary_file}")


def make_env():
    """Create the MiniGrid environment."""
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    return env


def train_instrumented_ppo(
    total_timesteps=50_000,
    log_freq=5,
    log_dir="logs/trajectories",
    model_save_path="models/instrumented_ppo",
):
    """
    Train PPO with detailed trajectory logging.
    
    Args:
        total_timesteps: Total training timesteps
        log_freq: Log trajectory data every N iterations
        log_dir: Directory to save trajectory logs
        model_save_path: Path to save the trained model
    """
    
    print("=" * 60)
    print("Instrumented PPO Training")
    print("=" * 60)
    print("This will train PPO and log detailed trajectory data")
    print("for creating educational visualizations.")
    print("=" * 60)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Logging frequency: every {log_freq} iterations")
    print(f"Log directory: {log_dir}")
    print("=" * 60)
    
    # Create environment
    vec_env = DummyVecEnv([make_env])
    
    # Create PPO model with standard parameters
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        n_steps=128,  # Shorter rollouts for more frequent logging
        batch_size=64,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,  # GAE parameter (lambda in the equations)
        learning_rate=3e-4,
        clip_range=0.2,  # epsilon in L^CLIP
        ent_coef=0.01,  # entropy coefficient
        vf_coef=0.5,  # value function coefficient
        max_grad_norm=0.5,
        verbose=1,
    )
    
    # Create logger callback
    logger = TrajectoryLogger(log_freq=log_freq, log_dir=log_dir, verbose=1)
    
    # Train with logging
    print("\nStarting training with trajectory logging...\n")
    model.learn(total_timesteps=total_timesteps, callback=logger)
    
    # Save the model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    model.save(model_save_path)
    print(f"\n✓ Model saved to: {model_save_path}.zip")
    
    vec_env.close()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Trajectory data saved in: {log_dir}")
    print(f"Use visualize_iteration.py to create visualizations")
    print("=" * 60)
    
    return model_save_path, log_dir


def extract_single_episode(log_dir, iteration=None):
    """
    Extract a complete episode trajectory from logged data.
    Useful for creating visualizations of a single episode.
    
    Args:
        log_dir: Directory containing trajectory logs
        iteration: Specific iteration to use (None = latest)
    """
    
    # Find all trajectory files
    traj_files = sorted([
        f for f in os.listdir(log_dir) 
        if f.startswith("trajectory_iter_") and f.endswith(".json")
    ])
    
    if not traj_files:
        print(f"No trajectory files found in {log_dir}")
        return None
    
    # Select file
    if iteration is not None:
        target_file = f"trajectory_iter_{iteration}.json"
        if target_file not in traj_files:
            print(f"Trajectory for iteration {iteration} not found")
            return None
    else:
        target_file = traj_files[-1]  # Most recent
    
    # Load data
    file_path = os.path.join(log_dir, target_file)
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    print(f"Loaded trajectory from iteration {data['iteration']}")
    print(f"  Steps: {data['n_steps']}")
    print(f"  Gamma: {data['gamma']}")
    print(f"  GAE lambda: {data['gae_lambda']}")
    print(f"  Clip range: {data['clip_range']}")
    
    return data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train PPO with instrumentation for educational demos"
    )
    parser.add_argument("--timesteps", type=int, default=50_000,
                        help="Total training timesteps")
    parser.add_argument("--log-freq", type=int, default=5,
                        help="Log trajectory every N iterations")
    parser.add_argument("--log-dir", type=str, default="logs/trajectories",
                        help="Directory to save trajectory logs")
    parser.add_argument("--model", type=str, default="models/instrumented_ppo",
                        help="Path to save trained model")
    
    args = parser.parse_args()
    
    train_instrumented_ppo(
        total_timesteps=args.timesteps,
        log_freq=args.log_freq,
        log_dir=args.log_dir,
        model_save_path=args.model,
    )

