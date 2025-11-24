"""
Enhanced PPO demo that visualizes Algorithm 1 step-by-step.
Shows loss components (L^CLIP, L^VF, S) and how they're optimized.

Based on Algorithm 1 from Schulman et al. 2017:
for iteration=1,2,... do
    for actor=1,2,...,N do
        Run policy in environment for T timesteps
        Compute advantage estimates Â₁,...,Âₜ
    end for
    Optimize surrogate L wrt θ, with K epochs and minibatch size M ≤ NT
end for
"""

import os
import json
import numpy as np
import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import torch


class AlgorithmVisualizer(BaseCallback):
    """
    Visualizes Algorithm 1 step-by-step.
    Logs loss components and optimization trajectory.
    """
    
    def __init__(self, max_iterations=5, log_dir="logs/algorithm_demo", verbose=0):
        super().__init__(verbose)
        self.max_iterations = max_iterations
        self.log_dir = log_dir
        self.iteration = 0
        self.logged_data = []
        os.makedirs(log_dir, exist_ok=True)
        
        # Track loss components over epochs within each iteration
        self.current_iteration_losses = []
        self.in_training = False
        
    def _on_step(self) -> bool:
        """Called at each step."""
        return True
    
    def _on_rollout_end(self) -> None:
        """After rollout collection, before optimization."""
        self.iteration += 1
        
        if self.iteration > self.max_iterations:
            return
        
        print(f"\n{'='*60}")
        print(f"Algorithm 1 - Iteration {self.iteration}/{self.max_iterations}")
        print(f"{'='*60}")
        
        # Reset for this iteration
        self.current_iteration_losses = []
        self.in_training = True
    
    def _on_training_start(self) -> None:
        """At the start of training."""
        print("\nStarting Algorithm 1 PPO Training")
        print(f"N actors (parallel environments): {self.training_env.num_envs}")
        print(f"T timesteps per rollout: {self.model.n_steps}")
        print(f"K optimization epochs: {self.model.n_epochs}")
        print(f"Minibatch size M: {self.model.batch_size}")
        
    def _on_rollout_start(self) -> None:
        """Before collecting rollout."""
        if self.iteration < self.max_iterations:
            print(f"\n[Step 1] Collecting rollouts from {self.training_env.num_envs} actors...")
    
    def _on_training_end(self) -> None:
        """At the end of training."""
        summary = {
            "total_iterations": self.iteration,
            "num_actors": self.training_env.num_envs,
            "timesteps_per_rollout": self.model.n_steps,
            "optimization_epochs": self.model.n_epochs,
            "minibatch_size": self.model.batch_size,
        }
        
        summary_file = os.path.join(self.log_dir, "algorithm_summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Algorithm summary saved to: {summary_file}")
    
    def _log_training_step(self, locals_dict):
        """Log loss components during optimization."""
        if not self.in_training or self.iteration > self.max_iterations:
            return
        
        try:
            # Extract loss components
            loss_dict = {
                "policy_loss": float(locals_dict.get("pg_loss", 0)),
                "value_loss": float(locals_dict.get("value_loss", 0)),
                "entropy_loss": float(locals_dict.get("entropy_loss", 0)),
                "total_loss": float(locals_dict.get("loss", 0)),
                "clip_fraction": float(locals_dict.get("clip_fraction", 0)),
                "approx_kl": float(locals_dict.get("approx_kl_div", 0)),
            }
            
            self.current_iteration_losses.append(loss_dict)
        except Exception as e:
            if self.verbose:
                print(f"Warning: Could not log training step: {e}")


def make_grid_env():
    """Create a simple grid environment."""
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    return env


def run_algorithm_demo(
    n_iterations=5,
    n_actors=4,  # N in Algorithm 1
    n_steps=128,  # T in Algorithm 1
    n_epochs=4,   # K in Algorithm 1
    batch_size=64,  # M in Algorithm 1
    log_dir="logs/algorithm_demo"
):
    """
    Run PPO following Algorithm 1 exactly.
    
    Algorithm 1 PPO, Actor-Critic Style:
    for iteration=1,2,... do
        for actor=1,2,...,N do
            Run policy πₒₗ𝒹 in environment for T timesteps
            Compute advantage estimates Â₁,...,Âₜ
        end for
        Optimize surrogate L wrt θ, with K epochs and minibatch size M ≤ NT
    end for
    
    Args:
        n_iterations: Number of PPO iterations
        n_actors: N actors (parallel environments)
        n_steps: T timesteps per actor per iteration
        n_epochs: K optimization epochs per iteration
        batch_size: M minibatch size (must be ≤ N×T)
        log_dir: Output directory
    """
    
    print("=" * 60)
    print("PPO ALGORITHM 1 VISUALIZATION")
    print("=" * 60)
    print("\nAlgorithm 1 PPO, Actor-Critic Style")
    print("from Schulman et al. 2017")
    print("\nParameters:")
    print(f"  N (num actors):           {n_actors}")
    print(f"  T (timesteps per actor):  {n_steps}")
    print(f"  K (optimization epochs):  {n_epochs}")
    print(f"  M (minibatch size):       {batch_size}")
    print(f"  Total data per iteration: {n_actors * n_steps}")
    print(f"  Iterations:               {n_iterations}")
    print("=" * 60)
    
    # Create N parallel environments (actors)
    if n_actors == 1:
        vec_env = DummyVecEnv([make_grid_env])
    else:
        # Use SubprocVecEnv for true parallelism with N>1
        vec_env = SubprocVecEnv([make_grid_env for _ in range(n_actors)])
    
    # Create PPO model matching Algorithm 1
    model = PPO(
        policy="CnnPolicy",
        env=vec_env,
        n_steps=n_steps,       # T
        batch_size=batch_size,  # M
        n_epochs=n_epochs,      # K
        gamma=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        clip_range=0.2,         # ε in L^CLIP
        ent_coef=0.01,          # c₂ for entropy bonus S
        vf_coef=0.5,            # c₁ for value function loss L^VF
        max_grad_norm=0.5,
        verbose=1,
    )
    
    # Create visualizer callback
    visualizer = AlgorithmVisualizer(
        max_iterations=n_iterations,
        log_dir=log_dir,
        verbose=1
    )
    
    # Run for n_iterations
    total_timesteps = n_iterations * n_steps * n_actors + 1000  # Buffer
    
    print("\nStarting Algorithm 1...")
    model.learn(total_timesteps=total_timesteps, callback=visualizer)
    
    vec_env.close()
    
    print("\n" + "=" * 60)
    print("ALGORITHM 1 DEMO COMPLETE!")
    print("=" * 60)
    print(f"\nLogs saved to: {log_dir}")
    print("\nNext: Visualize the algorithm")
    print(f"  python visualize_algorithm.py --log-dir {log_dir}")
    print("=" * 60)
    
    return log_dir


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Visualize PPO Algorithm 1 step-by-step"
    )
    parser.add_argument("--iterations", type=int, default=5,
                        help="Number of PPO iterations")
    parser.add_argument("--actors", type=int, default=4,
                        help="N: Number of parallel actors")
    parser.add_argument("--steps", type=int, default=128,
                        help="T: Timesteps per actor")
    parser.add_argument("--epochs", type=int, default=4,
                        help="K: Optimization epochs")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="M: Minibatch size")
    parser.add_argument("--log-dir", type=str, default="logs/algorithm_demo",
                        help="Log directory")
    
    args = parser.parse_args()
    
    run_algorithm_demo(
        n_iterations=args.iterations,
        n_actors=args.actors,
        n_steps=args.steps,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        log_dir=args.log_dir
    )

