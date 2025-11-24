# PPO Grid-World Demo

A comprehensive educational demonstration of **Proximal Policy Optimization (PPO)** in a grid-world environment. This project is designed to help you understand PPO's inner workings through visualizations and videos suitable for presentations and teaching.

## 📋 Overview

This repository contains:

1. **Basic PPO Training** - Train PPO agents on MiniGrid environments
2. **Video Recording** - Generate videos showing trained agent behavior
3. **Instrumented Training** - Train with detailed logging of PPO's internal state
4. **Educational Visualizations** - Multi-panel figures showing:
   - Trajectory collection
   - TD errors and value predictions
   - GAE advantage computation
   - Policy ratios and clipping
   - Before/after comparisons

Perfect for:
- **⭐ Quick formula demonstrations** - Show PPO algorithm in 30 seconds with real grid paths
- Academic presentations on PPO
- Teaching reinforcement learning concepts
- Understanding how PPO works internally
- Creating demo videos for slides

## 🧱 Modular Layout (2025 Refresh)

The repo now follows a plug-in style structure so new algorithms (TRPO, GRPO, DPO, …) can reuse the same environment, loggers, and visualizers:

- `algorithms/` – runner scaffolding plus per-algorithm modules (`algorithms/ppo/quick_demo.py`)
- `envs/` – shared MiniGrid factory + wrappers (`envs/base_env.py`)
- `loggers/` – rollout loggers that feed every visualization (`loggers/quick_demo_logger.py`)
- `visualizers/` – reusable plotting libraries (`visualizers/detailed.py`, `visualizers/summary.py`)
- `cli/` – canonical entry points (`python -m cli.run_demo …`, `python -m cli.visualize …`)
- `legacy/original_scripts/` – frozen copies of the pre-refactor scripts for debugging regressions

Back-compatibility: the old top-level scripts (e.g., `demo_quick_ppo.py`, `visualize_iteration_detailed.py`) now delegate into these modules, so existing commands continue to work while new algorithms can plug in next to PPO.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd PPO_demo

# Create and activate a virtual environment (recommended)
python -m venv venv

# Activate the virtual environment:
# On macOS/Linux:
source venv/bin/activate

# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install ffmpeg (required for video recording)
# macOS:
brew install ffmpeg

# Ubuntu/Debian:
sudo apt-get install ffmpeg

# Windows:
# Download from https://ffmpeg.org/download.html
```

### Basic Usage

**Option A: Quick Demo (30 seconds - Shows Algorithm, Not Performance)**

Perfect for presentations - illustrates PPO mechanics with real grid trajectory:

```bash
# Run just 3 PPO iterations with actual grid positions
python demo_quick_ppo.py --iterations 3

# Visualize the results on the actual grid
python visualize_grid_demo.py --log-dir logs/quick_demo
```

This creates visualizations showing:
- Agent's actual path on the 8×8 grid
- PPO formulas with real values
- Where clipping occurs
- Color-coded by advantages (green=good, red=bad)

**Option B: Full Training (5-10 minutes - Shows Learning)**

For showing agent improvement over time:

```bash
# Train a PPO agent
python train_ppo.py --timesteps 100000

# Record a video of the trained agent
python record_video.py --model models/ppo_minigrid_empty8x8
```

The video will be saved in `videos/` directory as an MP4 file.

### New unified CLI (optional)

```bash
# Run a demo via the algorithm registry
python -m cli.run_demo --algo ppo --iterations 3 --steps 64

# Generate either detailed or summary figures
python -m cli.visualize detailed --log-dir logs/quick_demo
python -m cli.visualize summary --log-dir logs/quick_demo --max-iters 20
```

## 📚 Detailed Usage

### 0a. Algorithm 1 Visualization (`demo_algorithm_visualization.py`) ⭐ NEW

**Purpose:** Visualize how Algorithm 1 from the PPO paper executes step-by-step, showing loss components.

Perfect for explaining **how the formulas get computed and optimized** in each iteration.

```bash
# Run Algorithm 1 with N actors (parallel environments)
python demo_algorithm_visualization.py --iterations 5 --actors 4

# Visualize the algorithm execution
python visualize_algorithm.py --log-dir logs/algorithm_demo
```

**What you get:**

A comprehensive visualization showing:

1. **Algorithm 1 Structure**: The actual pseudocode with your parameters
   - Shows N actors collecting rollouts in parallel
   - T timesteps per actor
   - K epochs of optimization
   - Minibatch size M

2. **Objective Function Formula**: L^CLIP+VF+S(θ)
   - Complete mathematical formulation
   - All coefficients (c₁=0.5, c₂=0.01, ε=0.2)

3. **Loss Components Over Iterations**:
   - **L^CLIP**: Policy loss with clipping
   - **L^VF**: Value function loss
   - **S**: Entropy bonus
   - Shows how each is optimized

4. **GAE Advantage Computation**:
   - Step-by-step: δ_t → Â_t
   - Formula with actual γ and λ values

5. **Clipping Behavior**:
   - Fraction of ratios clipped per iteration
   - Shows when clipping is active

**Key for presentations:** This directly matches the paper's Algorithm 1 and shows how each formula component (L^CLIP, L^VF, S) gets optimized through K epochs with minibatch SGD.

### 0b. Quick Grid Demo (`demo_quick_ppo.py` + `visualize_grid_demo.py`) ⭐ NEW

**Purpose:** Show PPO algorithm mechanics in ~30 seconds with actual grid trajectory.

This is perfect when you need to **illustrate the training procedure with formulas**, not achieve good agent performance.

```bash
# Quick demo (just 3 iterations, ~30 seconds)
python demo_quick_ppo.py --iterations 3 --steps 64

# Visualize on the actual grid
python visualize_grid_demo.py --log-dir logs/quick_demo

# Rich storyline (20 PPO iterations)
python demo_quick_ppo.py --iterations 20 --steps 64

# Render detailed per-iteration plots (all iterations if --iteration omitted)
MPLCONFIGDIR=/tmp/mpl python visualize_iteration_detailed.py --log-dir logs/quick_demo

# Summarize across iterations (endpoints + metrics)
MPLCONFIGDIR=/tmp/mpl python visualize_iterations_summary.py --log-dir logs/quick_demo --max-iters 20
```

**What you get:**

A comprehensive visualization showing:

1. **Actual Grid Trajectory**: The real path the agent took on the 8×8 grid
   - Each step numbered (0, 1, 2, ...)
   - Arrows showing movement
   - Color-coded by advantage:
     - 🟢 Green arrows = positive advantage (good actions)
     - 🔴 Red arrows = negative advantage (bad actions)

2. **PPO Formulas with Real Values**:
   - TD errors: δ_t = r_t + γV(s_{t+1}) - V(s_t)
   - GAE advantages: Â_t = Σ(γλ)^l δ_{t+l}
   - Policy ratios: r_t(θ) = π_θ / π_old
   - Clipped objective visualization

3. **All Metrics Plotted**:
   - Rewards per timestep
   - Value predictions
   - TD errors (green/red bars)
   - Advantages (green/red bars)
   - Policy ratios with clipping bounds

**Key insight:** Even if the agent performs poorly (wanders randomly), the visualization clearly shows how PPO's formulas work step-by-step. Perfect for educational purposes!

**Output:** 
- `logs/quick_demo/visualizations/iteration_N_complete.png` for each iteration
- Use these directly in your slides

**Customization:**
```bash
# More iterations for comparison
python demo_quick_ppo.py --iterations 5

# Longer rollouts
python demo_quick_ppo.py --iterations 3 --steps 128
```

### 1. Basic Training (`train_ppo.py`)

Train a PPO agent on MiniGrid-Empty-8x8-v0:

```bash
# Basic training (100k timesteps)
python train_ppo.py

# Longer training
python train_ppo.py --timesteps 200000

# Training with periodic checkpoints (for before/after comparisons)
python train_ppo.py --checkpoints --checkpoint-freq 20000
```

**Output:**
- Trained model saved to `models/ppo_minigrid_empty8x8.zip`
- Checkpoints saved (if using `--checkpoints` flag)
- Training progress printed to console

### 2. Video Recording (`record_video.py`)

Record videos of trained agents:

```bash
# Record a single video
python record_video.py --model models/ppo_minigrid_empty8x8

# Custom video length and output location
python record_video.py \
    --model models/ppo_minigrid_empty8x8 \
    --output videos/my_demo \
    --length 300 \
    --name my_ppo_agent

# Compare multiple checkpoints (early vs late training)
python record_video.py --compare \
    models/ppo_checkpoint_20000 \
    models/ppo_checkpoint_100000
```

**Output:**
- MP4 video files in `videos/` directory
- Use these in your slides or convert to GIF

### 3. Instrumented Training (`instrumented_ppo.py`)

Train PPO while logging detailed internal data for educational visualization:

```bash
# Train with instrumentation
python instrumented_ppo.py --timesteps 50000 --log-freq 5

# Custom logging frequency (log every 10 iterations)
python instrumented_ppo.py --log-freq 10
```

**Output:**
- Trained model saved to `models/instrumented_ppo.zip`
- Trajectory data saved to `logs/trajectories/trajectory_iter_*.json`
- Each log contains: states, actions, rewards, values, TD errors, advantages, policy ratios

**What gets logged:**
- Raw trajectory: states, actions, rewards
- Value predictions V(s_t)
- TD errors: δ_t = r_t + γV(s_{t+1}) - V(s_t)
- GAE advantages: Â_t
- Policy ratios: r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
- Clipped ratios and which steps were clipped

### 4. Visualization (`visualize_iteration.py`)

Create educational multi-panel visualizations from logged trajectory data:

```bash
# Visualize a specific trajectory
python visualize_iteration.py \
    --trajectory logs/trajectories/trajectory_iter_50.json

# Custom output directory
python visualize_iteration.py \
    --trajectory logs/trajectories/trajectory_iter_50.json \
    --output my_visualizations/
```

**Output:**

Five frames showing different aspects of PPO:

1. **Frame 1 - Trajectory Collection**
   - Grid-world with agent path
   - Table of collected (s, a, r) data
   - Rewards over time

2. **Frame 2 - TD Errors**
   - Value predictions V(s_t)
   - TD error computation: δ_t = r_t + γV(s_{t+1}) - V(s_t)
   - TD error plot (positive/negative)

3. **Frame 3 - GAE Advantages**
   - How advantages are computed from TD errors
   - Formula: Â_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
   - Advantage plot showing which actions were good/bad

4. **Frame 4 - Policy Ratios & Clipping**
   - Policy ratio: r_t(θ) = π_θ / π_old
   - Clipping boundaries [1-ε, 1+ε]
   - Which ratios were clipped

5. **Frame 5 - Complete Summary**
   - All metrics in one comprehensive view
   - Useful for slide with "everything at once"

**Using in presentations:**
- Import frames directly into PowerPoint/Keynote
- Show frame-by-frame to explain algorithm steps
- Use Frame 5 as a summary slide

## 🎓 Educational Use Cases

### Choosing the Right Demo

| Scenario | Use This | Time | Focus |
|----------|----------|------|-------|
| **Show Algorithm 1 with N actors** | `demo_algorithm_visualization.py` | 1 min | **How L^CLIP, L^VF, S are optimized** |
| Explain PPO formulas with grid | `demo_quick_ppo.py` + `visualize_grid_demo.py` | 30 sec | Agent trajectory + formulas |
| Show learning progress | `train_ppo.py --checkpoints` | 5-10 min | Agent improvement |
| Detailed algorithm walkthrough | `instrumented_ppo.py` + `visualize_iteration.py` | 5 min | All PPO components |
| Live demonstration | `record_video.py --live` | Real-time | Interactive demo |

### For Presentations

**Scenario 1: Explain Algorithm 1 and Loss Components** ⭐ NEW

```bash
# Run with multiple actors to match Algorithm 1
python demo_algorithm_visualization.py --iterations 5 --actors 4 --steps 128 --epochs 4

# Visualize
python visualize_algorithm.py --log-dir logs/algorithm_demo
```

Use this to explain:
1. "Here's Algorithm 1 from the paper" (show pseudocode panel)
2. "We have N=4 actors collecting T=128 timesteps each" (show structure)
3. "The objective function has three terms: L^CLIP, L^VF, and S" (show formula)
4. "Here's how each loss component evolves" (show 3 loss plots)
5. "We optimize with K=4 epochs of minibatch SGD" (show optimization)
6. "Clipping activates when ratios exceed [0.8, 1.2]" (show clip fraction)

**Perfect for:** Explaining the paper's algorithm and formulas

**Scenario 2: Explain PPO Formulas with Grid Trajectory**

```bash
# Run quick demo
python demo_quick_ppo.py --iterations 3

# Visualize on grid
python visualize_grid_demo.py --log-dir logs/quick_demo
```

Show the visualization to walk through:
1. "Here's where the agent went on the grid" (show arrows)
2. "For each step, we compute δ_t = r_t + γV(s_{t+1}) - V(s_t)" (show TD error bars)
3. "These become advantages via GAE" (show advantage bars, colored by good/bad)
4. "Then we clip the policy updates" (show ratio plot with clipping bounds)

**Key advantage:** Actual grid positions make it intuitive; formulas have real numbers from this trajectory.

**Scenario 2: Show PPO vs Untrained Agent**

```bash
# Train with checkpoints
python train_ppo.py --checkpoints --checkpoint-freq 20000

# Record comparison videos
python record_video.py --compare \
    models/ppo_checkpoint_20000 \
    models/ppo_checkpoint_100000
```

Show side-by-side: early agent wanders randomly, trained agent goes straight to goal.

**Scenario 3: Explain the PPO Algorithm Step-by-Step**

```bash
# Train with logging
python instrumented_ppo.py --timesteps 50000 --log-freq 10

# Create visualizations
python visualize_iteration.py \
    --trajectory logs/trajectories/trajectory_iter_50.json
```

Use the five frames to walk through:
1. "First, PPO collects a trajectory..." (Frame 1)
2. "Then it predicts values and computes TD errors..." (Frame 2)
3. "These become advantages via GAE..." (Frame 3)
4. "Finally, the policy is updated with clipping..." (Frame 4)

**Scenario 4: Demonstrate Clipping**

Use Frame 4 or Frame 5 to show:
- Red X marks where ratios were clipped
- "Without clipping, the update would be too large"
- "PPO's clipping keeps updates conservative"

### For Teaching

**Lab Exercise:**
1. Students train their own PPO agents
2. They record videos at different training stages
3. They create visualizations to understand the algorithm
4. Discussion: "What happens when you change clip_range?"

## 📊 Understanding the Output

### Grid-World Environment

**MiniGrid-Empty-8x8-v0:**
- 8×8 grid
- Agent starts at bottom-left (blue 'S')
- Goal at top-right (green 'G')
- Agent receives reward when reaching goal
- Partial observation (agent sees limited area)

**Actions:**
- 0: Turn left
- 1: Turn right
- 2: Move forward
- (environment-specific, check MiniGrid docs)

### PPO Hyperparameters

Default parameters in the scripts:

```python
gamma = 0.99           # Discount factor
gae_lambda = 0.95      # GAE lambda (λ in equations)
clip_range = 0.2       # PPO clipping parameter (ε)
n_steps = 2048         # Rollout length
n_epochs = 10          # Optimization epochs per rollout
batch_size = 64        # Minibatch size
learning_rate = 3e-4   # Learning rate
```

### Interpreting Visualizations

**TD Errors (δ_t):**
- Positive (green): State was better than expected
- Negative (red): State was worse than expected

**Advantages (Â_t):**
- Positive (green): Action was good (increase probability)
- Negative (red): Action was bad (decrease probability)

**Policy Ratios (r_t):**
- r_t = 1.0: Policy hasn't changed for this action
- r_t > 1.0: New policy assigns higher probability
- r_t < 1.0: New policy assigns lower probability
- Red X: Ratio was clipped (would change too much)

## 🎬 Creating Presentation Materials

### Converting MP4 to GIF

```bash
# Using ffmpeg
ffmpeg -i videos/ppo_minigrid_demo-step-0-to-step-200.mp4 \
       -vf "fps=10,scale=320:-1:flags=lanczos" \
       -loop 0 \
       demo.gif

# Or use online converter: ezgif.com, cloudconvert.com
```

### Embedding in Slides

**PowerPoint:**
1. Insert → Video → Video on My PC
2. Select the MP4 file
3. Set to play automatically or on click

**LaTeX Beamer:**
```latex
\begin{frame}{PPO Demo}
\movie[width=8cm,height=6cm,poster,autostart]{}{videos/demo.mp4}
\end{frame}
```

**Google Slides:**
1. Insert → Video
2. Upload the MP4
3. Adjust size and playback settings

## 🔧 Customization

### Using Different Environments

Modify `make_env()` in any script:

```python
def make_env():
    # Try different MiniGrid environments
    env = gym.make("MiniGrid-DoorKey-8x8-v0", render_mode="rgb_array")
    # Or: "MiniGrid-MultiRoom-N4-S5-v0"
    # Or: "MiniGrid-LavaCrossingS9N1-v0"
    
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    return env
```

### Adjusting Visualization Display

In `visualize_iteration.py`, change:

```python
# Show more/fewer steps in plots
self.display_steps = min(30, len(self.steps))  # Default: 20

# Show more/fewer steps in tables
n_show = min(10, self.display_steps)  # Default: 8
```

### Custom PPO Parameters

All scripts accept standard PPO hyperparameters. Example:

```python
model = PPO(
    policy="CnnPolicy",
    env=vec_env,
    gamma=0.99,           # Try 0.95, 0.999
    clip_range=0.2,       # Try 0.1, 0.3
    gae_lambda=0.95,      # Try 0.9, 0.98
    learning_rate=3e-4,   # Try 1e-4, 1e-3
    # ...
)
```

## 📁 Project Structure

```
PPO_demo/
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── guide_1.md                    # Implementation guide
├── guide_2.md                    # Visualization design guide
│
├── demo_quick_ppo.py             # ⭐ Quick demo with grid positions (NEW)
├── visualize_grid_demo.py        # ⭐ Grid visualization (NEW)
├── train_ppo.py                  # Basic PPO training
├── record_video.py               # Video recording utilities
├── instrumented_ppo.py           # Training with detailed logging
├── visualize_iteration.py        # Create visualizations
├── quick_demo.py                 # Automated full pipeline
├── run_example.sh                # Example workflow script
│
├── models/                       # Trained models (created)
│   ├── ppo_minigrid_empty8x8.zip
│   └── ppo_checkpoint_*.zip
│
├── videos/                       # Recorded videos (created)
│   └── *.mp4
│
├── logs/                         # Training logs (created)
│   ├── quick_demo/               # Quick demo with grid positions
│   │   ├── iteration_*.json      # Iteration data with positions
│   │   └── visualizations/       # Grid visualizations
│   └── trajectories/             # Detailed trajectory logs
│       ├── trajectory_iter_*.json
│       └── summary.json
│
└── visualizations/               # Generated figures (created)
    └── frame_*.png
```

## 🎯 Troubleshooting

### Common Issues

**1. "No module named minigrid"**
```bash
pip install minigrid
```

**2. "FFMPEG not found"**
- Install ffmpeg via your package manager (see Installation section)
- Make sure it's in your PATH

**3. Training is very slow**
- Normal on CPU; consider using GPU if available
- Reduce `--timesteps` for faster results
- Simple grid (Empty-8x8) trains fast (~5-10 minutes on CPU)

**4. Video file not created**
- Check that render_mode="rgb_array" in environment
- Ensure ffmpeg is properly installed
- Check console output for errors

**5. Visualization has no policy ratios**
- Policy ratios require re-evaluating the policy
- This happens automatically in instrumented_ppo.py
- If missing, check that training completed successfully

### Getting Help

- Check the guides: `guide_1.md` and `guide_2.md`
- Review the inline code comments
- MiniGrid docs: https://minigrid.farama.org/
- Stable-Baselines3 docs: https://stable-baselines3.readthedocs.io/

## 📖 References

This implementation is based on:

1. **Proximal Policy Optimization Algorithms**  
   Schulman et al., 2017  
   https://arxiv.org/abs/1707.06347

2. **High-Dimensional Continuous Control Using Generalized Advantage Estimation**  
   Schulman et al., 2016  
   https://arxiv.org/abs/1506.02438

3. **Stable-Baselines3**  
   https://stable-baselines3.readthedocs.io/

4. **MiniGrid Environment**  
   https://minigrid.farama.org/

5. **OpenAI Spinning Up**  
   https://spinningup.openai.com/en/latest/algorithms/ppo.html

## 📝 Citation

If you use this demo in academic work, consider citing:

```bibtex
@misc{ppo_gridworld_demo,
  title={PPO Grid-World Educational Demo},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/PPO_demo}
}
```

## 📄 License

MIT License - feel free to use for educational purposes.

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional environments
- More visualization types
- Interactive demos
- Comparison with other algorithms (A3C, TRPO)

---

**Happy Learning! 🎓🤖**

For questions or suggestions, please open an issue on GitHub.
