"""
Quick demo script - runs a complete pipeline for presentations.

This script will:
1. Train a PPO agent (quick training)
2. Record a video of the agent
3. Train with instrumentation
4. Create visualizations

Perfect for: "I need a demo NOW!"
"""

import os
import sys
import subprocess


def run_command(cmd, description):
    """Run a command and print status."""
    print("\n" + "=" * 60)
    print(f"Step: {description}")
    print("=" * 60)
    print(f"Command: {' '.join(cmd)}")
    print()
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ {description} - COMPLETED")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ {description} - FAILED")
        print(f"Error: {e}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠ {description} - INTERRUPTED BY USER")
        return False


def main():
    print("=" * 60)
    print("PPO GRID-WORLD QUICK DEMO")
    print("=" * 60)
    print("This will create a complete demo package:")
    print("  1. Trained PPO agent")
    print("  2. Video of the agent")
    print("  3. Educational visualizations")
    print()
    print("Estimated time: 10-15 minutes")
    print("=" * 60)
    
    response = input("\nProceed? (y/n): ").strip().lower()
    if response != 'y':
        print("Cancelled.")
        return
    
    # Step 1: Quick training
    success = run_command(
        ["python", "train_ppo.py", "--timesteps", "50000"],
        "Train PPO agent (quick - 50k timesteps)"
    )
    
    if not success:
        print("\nTraining failed. Cannot continue.")
        return
    
    # Step 2: Record video
    success = run_command(
        ["python", "record_video.py", 
         "--model", "models/ppo_minigrid_empty8x8",
         "--output", "videos",
         "--name", "quick_demo"],
        "Record video of trained agent"
    )
    
    if not success:
        print("\nVideo recording failed. Continuing anyway...")
    
    # Step 3: Train with instrumentation
    success = run_command(
        ["python", "instrumented_ppo.py",
         "--timesteps", "30000",
         "--log-freq", "5",
         "--log-dir", "logs/trajectories"],
        "Train with instrumentation for visualization"
    )
    
    if not success:
        print("\nInstrumented training failed. Cannot create visualizations.")
        return
    
    # Step 4: Find the most recent trajectory and visualize it
    log_dir = "logs/trajectories"
    
    if not os.path.exists(log_dir):
        print(f"\nLog directory not found: {log_dir}")
        return
    
    # Find trajectory files
    traj_files = sorted([
        f for f in os.listdir(log_dir)
        if f.startswith("trajectory_iter_") and f.endswith(".json")
    ])
    
    if not traj_files:
        print(f"\nNo trajectory files found in {log_dir}")
        return
    
    # Use a middle trajectory (not too early, not the last)
    if len(traj_files) >= 3:
        target_traj = traj_files[len(traj_files) // 2]  # Middle one
    else:
        target_traj = traj_files[-1]  # Most recent
    
    traj_path = os.path.join(log_dir, target_traj)
    
    success = run_command(
        ["python", "visualize_iteration.py",
         "--trajectory", traj_path,
         "--output", "visualizations"],
        f"Create visualizations from {target_traj}"
    )
    
    # Final summary
    print("\n" + "=" * 60)
    print("QUICK DEMO COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print()
    
    # Check what was created
    if os.path.exists("models/ppo_minigrid_empty8x8.zip"):
        print("✓ Trained model:")
        print("  - models/ppo_minigrid_empty8x8.zip")
    
    if os.path.exists("videos"):
        videos = [f for f in os.listdir("videos") if f.endswith('.mp4')]
        if videos:
            print("\n✓ Videos:")
            for v in videos[-3:]:  # Show last 3
                print(f"  - videos/{v}")
    
    if os.path.exists("visualizations"):
        frames = [f for f in os.listdir("visualizations") if f.startswith("frame_")]
        if frames:
            print("\n✓ Visualization frames:")
            for f in sorted(frames)[:5]:  # Show first 5
                print(f"  - visualizations/{f}")
    
    print("\n" + "=" * 60)
    print("Next steps:")
    print("=" * 60)
    print("1. Check videos/ for agent behavior videos")
    print("2. Check visualizations/ for educational frames")
    print("3. Import these into your presentation")
    print("\nFor more control, run individual scripts:")
    print("  - python train_ppo.py --help")
    print("  - python record_video.py --help")
    print("  - python instrumented_ppo.py --help")
    print("  - python visualize_iteration.py --help")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
        sys.exit(1)

