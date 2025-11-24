#!/bin/bash
# Example workflow for creating a PPO demo

set -e  # Exit on error

echo "======================================================================"
echo "PPO Grid-World Demo - Example Workflow"
echo "======================================================================"
echo ""

# Step 1: Train a basic PPO agent
echo "Step 1: Training PPO agent..."
python train_ppo.py --timesteps 100000

# Step 2: Record a video
echo ""
echo "Step 2: Recording video..."
python record_video.py --model models/ppo_minigrid_empty8x8

# Step 3: Train with checkpoints for comparison
echo ""
echo "Step 3: Training with checkpoints..."
python train_ppo.py --checkpoints --checkpoint-freq 20000 --timesteps 100000

# Step 4: Create comparison videos
echo ""
echo "Step 4: Creating comparison videos..."
python record_video.py --compare \
    models/ppo_checkpoint_20000 \
    models/ppo_checkpoint_100000

# Step 5: Train with instrumentation
echo ""
echo "Step 5: Training with instrumentation..."
python instrumented_ppo.py --timesteps 50000 --log-freq 5

# Step 6: Create visualizations
echo ""
echo "Step 6: Creating visualizations..."
# Find the most recent trajectory file
TRAJ_FILE=$(ls -t logs/trajectories/trajectory_iter_*.json | head -1)
python visualize_iteration.py --trajectory "$TRAJ_FILE"

echo ""
echo "======================================================================"
echo "Demo complete! Check the following directories:"
echo "  - models/        : Trained models"
echo "  - videos/        : MP4 videos"
echo "  - visualizations/: Educational frames"
echo "======================================================================"

