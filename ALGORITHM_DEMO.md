# PPO Algorithm 1 Visualization Guide

## Goal
Show how **Algorithm 1** from Schulman et al. (2017) executes and how the **loss components** (L^CLIP, L^VF, S) get computed and optimized in each iteration.

## Quick Start

```bash
# 1. Run Algorithm 1 with N=4 actors
python demo_algorithm_visualization.py --iterations 5 --actors 4

# 2. Visualize the execution
python visualize_algorithm.py --log-dir logs/algorithm_demo
```

Output: `logs/algorithm_demo/visualizations/algorithm_complete.png`

## What This Shows

### 1. Algorithm 1 Structure (from the Paper)

```
Algorithm 1 PPO, Actor-Critic Style

for iteration = 1, 2, ... do
    
    for actor = 1, 2, ..., N do
        Run policy π_old in environment for T timesteps
        Compute advantage estimates Â₁, ..., Âₜ
    end for
    
    Optimize surrogate L wrt θ, with K epochs and minibatch size M ≤ NT
    
end for
```

**Parameters shown:**
- N = number of actors (parallel environments)
- T = timesteps per actor
- K = optimization epochs
- M = minibatch size

### 2. Objective Function Formula

```
L^CLIP+VF+S(θ) = Ê_t[L^CLIP_t(θ) - c₁L^VF_t(θ) + c₂S[π_θ](s_t)]
```

Where:
- **L^CLIP_t** = min(r_t(θ)Â_t, clip(r_t, 1-ε, 1+ε)Â_t)
- **L^VF_t** = (V_θ(s_t) - V_t^target)²
- **S[π_θ](s_t)** = -Σ π_θ(a|s_t) log π_θ(a|s_t)

Coefficients:
- c₁ = 0.5 (value function weight)
- c₂ = 0.01 (entropy bonus weight)
- ε = 0.2 (clip range)

### 3. Loss Components Over Iterations

Three separate plots showing:
1. **L^CLIP** (Policy Loss): How the clipped surrogate objective evolves
2. **L^VF** (Value Loss): Mean squared error of value predictions
3. **S** (Entropy): Policy entropy (encourages exploration)

Each shows the optimization trajectory across iterations.

### 4. GAE Advantage Computation

Step-by-step breakdown:

**Step 1: Compute TD errors**
```
δ_t = r_t + γV(s_t+1) - V(s_t)
```

**Step 2: Compute GAE advantages**
```
Â_t = δ_t + (γλ)δ_t+1 + (γλ)²δ_t+2 + ...
```

With γ=0.99 (discount) and λ=0.95 (GAE parameter).

### 5. Clipping Behavior

Shows the fraction of policy ratios that were clipped per iteration.

Clipping occurs when: r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t) falls outside [1-ε, 1+ε] = [0.8, 1.2]

## Using in Your Presentation

### To Show: How Formulas Get Computed

1. **Start with Algorithm 1 panel**
   - "This is the algorithm from the paper"
   - Point to N actors, T timesteps, K epochs

2. **Show Objective Function**
   - "We optimize this combined objective"
   - Point to L^CLIP, L^VF, and S terms
   - Explain each component's role

3. **Show Loss Evolution**
   - "Here's how each component behaves during training"
   - Point to L^CLIP plot: "Policy improvement with clipping constraint"
   - Point to L^VF plot: "Value function accuracy"
   - Point to S plot: "Entropy for exploration"

4. **Show GAE Computation**
   - "Advantages are computed using GAE"
   - Walk through δ_t → Â_t formula

5. **Show Clipping in Action**
   - "When policy changes too fast, we clip"
   - Point to clip fraction bar chart

### To Show: N Actors Working in Parallel

Run with different N values:

```bash
# Single actor
python demo_algorithm_visualization.py --actors 1 --iterations 5

# 4 actors (matches paper)
python demo_algorithm_visualization.py --actors 4 --iterations 5

# 8 actors (more parallelism)
python demo_algorithm_visualization.py --actors 8 --iterations 5
```

Then explain: "Each actor collects T timesteps, giving N×T total samples per iteration"

### To Show: Optimization Process (K Epochs)

Vary K:

```bash
# Few epochs
python demo_algorithm_visualization.py --epochs 2 --iterations 5

# Standard (paper uses 3-15)
python demo_algorithm_visualization.py --epochs 4 --iterations 5

# Many epochs
python demo_algorithm_visualization.py --epochs 10 --iterations 5
```

Explain: "We do K passes over the same data, but clipping prevents overfitting"

## Parameters to Explore

### For Different Demonstrations:

**Fast demo (30 seconds):**
```bash
python demo_algorithm_visualization.py --iterations 3 --actors 2 --steps 64
```

**Standard demo (1 minute):**
```bash
python demo_algorithm_visualization.py --iterations 5 --actors 4 --steps 128
```

**Extended demo (2 minutes):**
```bash
python demo_algorithm_visualization.py --iterations 10 --actors 4 --steps 128
```

## What Makes This Different

Unlike the grid demo (`demo_quick_ppo.py`), this visualization:

✅ Shows **Algorithm 1 structure** explicitly  
✅ Shows **N parallel actors** (not just 1)  
✅ Shows **loss component decomposition** (L^CLIP, L^VF, S separately)  
✅ Shows **K epochs of optimization** per iteration  
✅ Focuses on **algorithm mechanics**, not agent behavior  

## Combining with Grid Demo

For a complete presentation:

1. **Start with Algorithm 1 visualization** (this demo)
   - Shows the high-level algorithm structure
   - Shows what gets optimized (the loss components)

2. **Then show Grid demo** (`demo_quick_ppo.py`)
   - Shows actual agent trajectory on a grid
   - Shows how formulas apply to real timesteps
   - Makes it concrete

This gives both the **abstract algorithm** and **concrete example**.

## Troubleshooting

**Q: I don't see loss values in the plots**

A: The current implementation logs trajectory data but not training losses. For full loss tracking, you'd need to instrument the training loop further or use TensorBoard logs.

**Q: Can I see the optimization trajectory in loss space?**

A: Yes! This would require logging the parameters θ after each gradient step and plotting them in 2D (using PCA or t-SNE). This is a great extension.

**Q: How do I show multiple actors visually?**

A: The visualization shows N in the algorithm panel. For a more visual representation, you could create multiple grid trajectories side-by-side (one per actor).

## Next Steps: Enhanced Visualizations

To add **loss landscape visualization**:
1. Log parameters θ after each gradient step
2. Compute loss on a grid around current θ
3. Plot contours with optimization trajectory

To add **per-epoch loss tracking**:
1. Hook into training loop to log after each minibatch
2. Show loss decreasing within each iteration's K epochs
3. Show the "staircase" pattern of PPO optimization

---

**Use this visualization when you want to explain the PPO algorithm itself, not just show a trained agent!**

