# What to Rerun After Fixes

## ✅ Fixed Issues:

1. **Position tracking** - Now properly captures agent grid positions
2. **Policy ratios** - Fixed tensor shape issue in ratio computation  
3. **Per-iteration logging** - Both demos now save complete data

## 🔄 Commands to Rerun:

### Step 1: Clean Old Logs

```bash
# Remove old incomplete logs
rm -rf logs/quick_demo logs/algorithm_demo
```

### Step 2: Run Quick Grid Demo

```bash
# Run with position tracking (should now work!)
python demo_quick_ppo.py --iterations 3 --steps 64

# Expected output:
#   ✓ Captured X position(s)  ← Should see this now!
#   ✓ Saved iteration 1 data to: logs/quick_demo/iteration_1.json
#   etc.
```

### Step 3: Visualize Grid Demo

```bash
# Create visualizations with REAL grid positions
python visualize_grid_demo.py --log-dir logs/quick_demo

# Expected output:
#   ✓ Saved: logs/quick_demo/visualizations/iteration_1_complete.png
#   Now with ACTUAL agent paths on the grid!
```

### Step 4: Run Algorithm Demo

```bash
# Run with N=4 actors
python demo_algorithm_visualization.py --iterations 5 --actors 4

# Expected output:
#   Algorithm 1 - Iteration 1/5
#   Algorithm 1 - Iteration 2/5
#   ...
#   ✓ Algorithm summary saved
```

### Step 5: Visualize Algorithm

```bash
# Create algorithm visualization
python visualize_algorithm.py --log-dir logs/algorithm_demo

# Expected output:
#   Loaded X iterations  ← Should be > 0 now!
#   ✓ Saved: logs/algorithm_demo/visualizations/algorithm_complete.png
```

## 🎯 What Should Work Now:

### Quick Demo (`demo_quick_ppo.py`):
- ✅ Real grid positions captured
- ✅ Policy ratios computed  
- ✅ Clipping data available
- ✅ Actual agent trajectories visualized

### Algorithm Demo (`demo_algorithm_visualization.py`):
- ✅ Per-iteration data saved
- ✅ Loss components tracked
- ✅ Algorithm structure shown with real parameters

## 📊 Expected Results:

### Grid Visualization Should Show:
- Actual numbered arrows on the 8×8 grid
- Real path the agent took (not random)
- Color-coded by advantages (green=good, red=bad)
- Policy ratios with clipping markers

### Algorithm Visualization Should Show:
- Algorithm 1 pseudocode with N=4, T=128, K=4
- Objective function formula
- (Loss plots will still be simplified - need deeper training hooks for real values)

## 🐛 If Something Still Doesn't Work:

### Check log files:
```bash
# Quick demo - should have positions and policy_ratios
cat logs/quick_demo/iteration_1.json | grep -A 5 "positions"
cat logs/quick_demo/iteration_1.json | grep -A 5 "policy_ratios"

# Algorithm demo - should have iteration files
ls logs/algorithm_demo/iteration_*.json
```

### Common issues:
1. **Still "positions": []** → Position wrapper not applied, check environment creation
2. **Still "policy_ratios": []** → Tensor shape still wrong, check error message
3. **"Loaded 0 iterations"** → No iteration JSON files created, check callback

## ⚡ Quick Test (30 seconds total):

```bash
# Clean
rm -rf logs/quick_demo

# Run quick test
python demo_quick_ppo.py --iterations 1 --steps 32

# Check if positions captured
cat logs/quick_demo/iteration_1.json | grep "positions" | head -1

# Should see: "positions": [[x, y, dir], [x, y, dir], ...]
# NOT: "positions": []
```

## 📝 Notes:

- Algorithm demo loss plots are still simplified (would need deeper SB3 instrumentation for real per-epoch values)
- The key fixes are: real grid positions and policy ratios
- These are the most important for educational demonstrations

