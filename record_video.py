"""
Video recording script for trained PPO agents.
Based on guide_1.md - Uses VecVideoRecorder for MP4 output.
"""

import os
import argparse
import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv


def make_env():
    """Create the MiniGrid environment with wrappers."""
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    return env


def record_video(
    model_path,
    video_folder="videos",
    video_length=200,
    video_name="ppo_minigrid_demo",
    num_episodes=1,
):
    """
    Record a video of the trained PPO agent.
    
    Args:
        model_path: Path to the trained model (without .zip extension)
        video_folder: Directory to save videos
        video_length: Maximum number of steps to record
        video_name: Prefix for the video file
        num_episodes: Number of episodes to record
    """
    
    print("=" * 60)
    print("PPO Grid-World Demo - Video Recording")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Output folder: {video_folder}")
    print(f"Video length: {video_length} steps")
    print(f"Number of episodes: {num_episodes}")
    print("=" * 60)
    
    # Create video folder
    os.makedirs(video_folder, exist_ok=True)
    
    # Create environment
    eval_env = DummyVecEnv([make_env])
    
    # Wrap with video recorder
    eval_env = VecVideoRecorder(
        eval_env,
        video_folder=video_folder,
        record_video_trigger=lambda step: step == 0,
        video_length=video_length,
        name_prefix=video_name,
    )
    
    # Load trained model
    print("\nLoading model...")
    model = PPO.load(model_path, env=eval_env)
    print("✓ Model loaded successfully")
    
    # Run episodes
    print(f"\nRecording {num_episodes} episode(s)...")
    obs = eval_env.reset()
    
    for step in range(video_length):
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = eval_env.step(action)
        
        # Check if episode ended
        if dones[0]:
            print(f"  Episode completed at step {step+1}")
            if num_episodes > 1:
                obs = eval_env.reset()
                num_episodes -= 1
            else:
                break
    
    eval_env.close()
    
    # Find the created video file
    video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
    if video_files:
        latest_video = sorted(video_files)[-1]
        video_path = os.path.join(video_folder, latest_video)
        print(f"\n✓ Video saved to: {video_path}")
        print(f"  You can use this video in your slides or convert it to GIF")
    
    return video_path if video_files else None


def record_comparison(
    model_paths,
    video_folder="videos/comparison",
    video_length=200,
):
    """
    Record videos from multiple checkpoints for comparison.
    
    Args:
        model_paths: List of model paths (e.g., early and late checkpoints)
        video_folder: Directory to save comparison videos
        video_length: Maximum steps per video
    """
    
    print("=" * 60)
    print("Recording Comparison Videos")
    print("=" * 60)
    
    os.makedirs(video_folder, exist_ok=True)
    
    video_paths = []
    for i, model_path in enumerate(model_paths):
        print(f"\n[{i+1}/{len(model_paths)}] Recording: {model_path}")
        
        model_name = os.path.basename(model_path)
        video_path = record_video(
            model_path=model_path,
            video_folder=video_folder,
            video_length=video_length,
            video_name=f"comparison_{model_name}",
            num_episodes=1,
        )
        
        video_paths.append(video_path)
    
    print("\n" + "=" * 60)
    print("Comparison Videos Created")
    print("=" * 60)
    print("You can now show these side-by-side to demonstrate learning:")
    for path in video_paths:
        print(f"  - {path}")
    print("=" * 60)
    
    return video_paths


def record_live_demo():
    """
    Run a live demo (no video saved, just displays in window).
    WARNING: Only use if you have display access and trust the machine.
    """
    
    print("=" * 60)
    print("Live Demo Mode")
    print("=" * 60)
    print("This will open a window showing the agent in action.")
    print("Press Ctrl+C to stop.")
    print("=" * 60)
    
    # Create environment with 'human' render mode for live display
    env = gym.make("MiniGrid-Empty-8x8-v0", render_mode="human")
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    
    # Load model
    model_path = "models/ppo_minigrid_empty8x8"
    print(f"\nLoading model from {model_path}...")
    
    # Note: For live demo, we need to load without specifying env
    # Then create a compatible DummyVecEnv
    vec_env = DummyVecEnv([lambda: env])
    model = PPO.load(model_path, env=vec_env)
    
    print("✓ Model loaded. Starting demo...\n")
    
    try:
        for episode in range(5):  # Run 5 episodes
            obs = vec_env.reset()
            done = False
            step = 0
            total_reward = 0
            
            print(f"Episode {episode + 1}:")
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = vec_env.step(action)
                total_reward += reward[0]
                step += 1
                done = done[0]
            
            print(f"  Completed in {step} steps, reward: {total_reward:.2f}")
    
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    
    finally:
        vec_env.close()
        print("\n✓ Demo completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record videos of trained PPO agent")
    parser.add_argument("--model", type=str, default="models/ppo_minigrid_empty8x8",
                        help="Path to trained model (without .zip)")
    parser.add_argument("--output", type=str, default="videos",
                        help="Output directory for videos")
    parser.add_argument("--length", type=int, default=200,
                        help="Video length in steps")
    parser.add_argument("--name", type=str, default="ppo_minigrid_demo",
                        help="Video filename prefix")
    parser.add_argument("--compare", nargs="+", type=str,
                        help="Record comparison videos from multiple models")
    parser.add_argument("--live", action="store_true",
                        help="Run live demo instead of recording")
    
    args = parser.parse_args()
    
    if args.live:
        record_live_demo()
    elif args.compare:
        record_comparison(
            model_paths=args.compare,
            video_folder=args.output,
            video_length=args.length,
        )
    else:
        record_video(
            model_path=args.model,
            video_folder=args.output,
            video_length=args.length,
            video_name=args.name,
        )

