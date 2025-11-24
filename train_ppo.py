"""
Basic PPO training script for MiniGrid environment.
Based on guide_1.md - Simple training with Stable-Baselines3.
"""

import os
import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np


class ProgressCallback(BaseCallback):
    """Callback to track training progress."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        # Log episode statistics
        if len(self.model.ep_info_buffer) > 0:
            for info in self.model.ep_info_buffer:
                if "episode" in info:
                    self.episode_rewards.append(info["episode"]["r"])
                    self.episode_lengths.append(info["episode"]["l"])
        return True


def make_env():
    """
    Create a MiniGrid environment with appropriate wrappers.
    Uses a small empty grid for fast training and easy visualization.
    """
    # Small, simple grid; agent must reach the green goal
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
    
    # Wrap to get image observations suitable for CNN policy
    env = RGBImgPartialObsWrapper(env)  # Partial observation
    env = ImgObsWrapper(env)  # Convert to proper image format
    
    return env


def train_ppo(
    total_timesteps=100_000,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    clip_range=0.2,
    save_path="models",
    model_name="ppo_minigrid_empty8x8",
):
    """
    Train a PPO agent on MiniGrid-Empty-8x8-v0.
    
    Args:
        total_timesteps: Total number of training timesteps
        n_steps: Number of steps to collect per rollout
        batch_size: Minibatch size for optimization
        n_epochs: Number of epochs for each rollout
        learning_rate: Learning rate for optimizer
        gamma: Discount factor
        clip_range: PPO clipping parameter (epsilon)
        save_path: Directory to save the model
        model_name: Name of the saved model file
    """
    
    # Create save directory
    os.makedirs(save_path, exist_ok=True)
    
    print("=" * 60)
    print("PPO Grid-World Demo - Training")
    print("=" * 60)
    print(f"Environment: MiniGrid-Empty-8x8-v0")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"PPO parameters:")
    print(f"  - n_steps: {n_steps}")
    print(f"  - batch_size: {batch_size}")
    print(f"  - n_epochs: {n_epochs}")
    print(f"  - learning_rate: {learning_rate}")
    print(f"  - gamma: {gamma}")
    print(f"  - clip_range: {clip_range}")
    print("=" * 60)
    
    # Create vectorized environment
    vec_env = DummyVecEnv([make_env])
    
    # Create PPO model with CNN policy
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        learning_rate=learning_rate,
        clip_range=clip_range,
        verbose=1,
        tensorboard_log="./tensorboard_logs/",
    )
    
    # Create callback
    callback = ProgressCallback()
    
    # Train the model
    print("\nStarting training...\n")
    model.learn(total_timesteps=total_timesteps, callback=callback)
    
    # Save the trained model
    model_path = os.path.join(save_path, model_name)
    model.save(model_path)
    print(f"\n✓ Model saved to: {model_path}.zip")
    
    # Save intermediate checkpoints for comparison
    early_model_path = os.path.join(save_path, f"{model_name}_early")
    print(f"✓ You can compare with early checkpoints for demo purposes")
    
    vec_env.close()
    
    # Print training summary
    if callback.episode_rewards:
        print("\n" + "=" * 60)
        print("Training Summary")
        print("=" * 60)
        print(f"Episodes completed: {len(callback.episode_rewards)}")
        print(f"Average episode reward: {np.mean(callback.episode_rewards[-100:]):.2f}")
        print(f"Average episode length: {np.mean(callback.episode_lengths[-100:]):.2f}")
        print("=" * 60)
    
    return model_path


def train_with_checkpoints(total_timesteps=100_000, checkpoint_freq=20_000):
    """
    Train with periodic checkpoints to show learning progress.
    Useful for creating before/after comparison videos.
    """
    
    save_path = "models"
    os.makedirs(save_path, exist_ok=True)
    
    vec_env = DummyVecEnv([make_env])
    
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        learning_rate=3e-4,
        clip_range=0.2,
        verbose=1,
    )
    
    checkpoints = []
    for i, steps in enumerate(range(checkpoint_freq, total_timesteps + 1, checkpoint_freq)):
        print(f"\n{'='*60}")
        print(f"Training checkpoint {i+1}: {steps} timesteps")
        print(f"{'='*60}")
        
        model.learn(total_timesteps=checkpoint_freq, reset_num_timesteps=False)
        
        checkpoint_path = os.path.join(save_path, f"ppo_checkpoint_{steps}")
        model.save(checkpoint_path)
        checkpoints.append(checkpoint_path)
        print(f"✓ Checkpoint saved: {checkpoint_path}.zip")
    
    vec_env.close()
    
    print(f"\n✓ All checkpoints saved:")
    for cp in checkpoints:
        print(f"  - {cp}.zip")
    
    return checkpoints


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PPO on MiniGrid")
    parser.add_argument("--timesteps", type=int, default=100_000, 
                        help="Total training timesteps")
    parser.add_argument("--checkpoints", action="store_true",
                        help="Train with periodic checkpoints")
    parser.add_argument("--checkpoint-freq", type=int, default=20_000,
                        help="Frequency of checkpoints (if --checkpoints is used)")
    
    args = parser.parse_args()
    
    if args.checkpoints:
        train_with_checkpoints(
            total_timesteps=args.timesteps,
            checkpoint_freq=args.checkpoint_freq
        )
    else:
        train_ppo(total_timesteps=args.timesteps)

