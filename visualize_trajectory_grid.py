"""
Create a beautiful, focused visualization of agent trajectory on the grid.
Fixed version with no overlapping and formulas outside grid.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D


class GridTrajectoryVisualizer:
    """Focused grid trajectory visualization with clean layout."""
    
    DIRECTIONS = {
        0: '→',  # Right
        1: '↓',  # Down  
        2: '←',  # Left
        3: '↑',  # Up
    }
    
    def __init__(self, trajectory_data, output_dir="visualizations"):
        self.data = trajectory_data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.iteration = trajectory_data["iteration"]
        self.positions = trajectory_data.get("positions", [])
        self.steps = trajectory_data.get("steps", [])
        self.grid_size = 8
        
        # Get goal position
        self.goal_pos = tuple(trajectory_data.get("goal_pos", (6, 6)))
        
    def create_grid_visualization(self):
        """Create a large, beautiful grid trajectory plot."""
        
        if not self.positions or len(self.positions) < 2:
            print(f"⚠ No position data for iteration {self.iteration}")
            return None
        
        # Create figure with two panels: grid (left) and info (right)
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(1, 2, width_ratios=[2.5, 1], wspace=0.25)
        
        ax_grid = fig.add_subplot(gs[0, 0])
        ax_info = fig.add_subplot(gs[0, 1])
        
        # Title
        fig.suptitle(
            f'PPO Agent Trajectory - Iteration {self.iteration}\n'
            f'Path on 8×8 Grid with Timestep Indexing',
            fontsize=16, fontweight='bold', y=0.96
        )
        
        # Get actual start and goal
        actual_start = tuple(self.positions[0][:2]) if self.positions else (1, 1)
        actual_goal = self.goal_pos  # Use the fixed goal position
        
        # Draw the grid (with reward coloring)
        self._draw_grid(ax_grid, actual_start, actual_goal)
        
        # Draw trajectory with smart timestep display
        self._draw_trajectory_smart(ax_grid)
        
        # Info panel (formulas and legend)
        self._draw_info_panel(ax_info)
        
        # Formatting for grid
        ax_grid.set_xlim(-0.5, self.grid_size - 0.5)
        ax_grid.set_ylim(-0.5, self.grid_size - 0.5)
        ax_grid.set_aspect('equal')
        ax_grid.invert_yaxis()  # MiniGrid convention
        
        ax_grid.set_xlabel('X Position', fontsize=13, fontweight='bold')
        ax_grid.set_ylabel('Y Position', fontsize=13, fontweight='bold')
        ax_grid.set_xticks(range(self.grid_size))
        ax_grid.set_yticks(range(self.grid_size))
        ax_grid.grid(True, alpha=0.25, linewidth=0.5)
        
        # Remove ticks and labels from info panel
        ax_info.set_xticks([])
        ax_info.set_yticks([])
        ax_info.spines['top'].set_visible(False)
        ax_info.spines['right'].set_visible(False)
        ax_info.spines['bottom'].set_visible(False)
        ax_info.spines['left'].set_visible(False)
        
        # Save
        output_path = os.path.join(
            self.output_dir, 
            f"trajectory_grid_iter_{self.iteration}.png"
        )
        fig.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        
        print(f"✓ Saved: {output_path}")
        return output_path
    
    def _draw_grid(self, ax, actual_start, actual_end):
        """Draw the 8x8 grid with actual start/end marked and reward coloring."""
        
        # Color grid cells with RED-GREEN gradient based on distance to goal
        # RED = far from goal (negative reward), GREEN = close to goal (positive reward)
        goal_x, goal_y = self.goal_pos
        max_dist = np.sqrt((self.grid_size - 1)**2 * 2)  # Max possible distance
        
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                # Calculate Euclidean distance to goal
                dist = np.sqrt((x - goal_x)**2 + (y - goal_y)**2)
                # Normalize to [0, 1] where 0 = goal, 1 = farthest
                normalized_dist = dist / max_dist
                
                # Use Red-Green diverging colormap
                # 0.0 (goal) = dark green (positive reward)
                # 0.5 (medium) = yellow/neutral
                # 1.0 (far) = dark red (negative reward)
                color = plt.cm.RdYlGn_r(normalized_dist)  # _r reverses: red=far, green=close
                
                rect = patches.Rectangle(
                    (x - 0.5, y - 0.5), 1, 1,
                    facecolor=color, edgecolor='none', alpha=0.5, zorder=0
                )
                ax.add_patch(rect)
        
        # Draw grid lines
        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color='gray', linewidth=0.8, alpha=0.3)
            ax.axvline(i - 0.5, color='gray', linewidth=0.8, alpha=0.3)
        
        # Mark actual START position
        start_x, start_y = actual_start
        start_rect = patches.Rectangle(
            (start_x - 0.5, start_y - 0.5), 1, 1,
            linewidth=2, edgecolor='blue', facecolor='lightblue', 
            alpha=0.25, zorder=1
        )
        ax.add_patch(start_rect)
        ax.text(
            start_x, start_y - 0.35, 'START',
            ha='center', va='center', fontsize=9, 
            fontweight='bold', color='blue', zorder=2
        )
        
        # Mark actual GOAL position (fixed, not where agent ended)
        goal_x, goal_y = actual_end
        goal_rect = patches.Rectangle(
            (goal_x - 0.5, goal_y - 0.5), 1, 1,
            linewidth=3, edgecolor='darkgreen', facecolor='lightgreen',
            alpha=0.5, zorder=1
        )
        ax.add_patch(goal_rect)
        ax.text(
            goal_x, goal_y, 'GOAL',
            ha='center', va='center', fontsize=10,
            fontweight='bold', color='darkgreen', zorder=2
        )
    
    def _draw_trajectory_smart(self, ax):
        """Draw trajectory with intelligent timestep labeling (no overlap)."""
        
        n_steps = min(len(self.positions) - 1, len(self.steps))
        advantages = [s.get('advantage', 0) for s in self.steps]
        
        # Normalize advantages for color intensity
        if advantages:
            adv_array = np.array(advantages)
            adv_range = adv_array.max() - adv_array.min()
            if adv_range == 0:
                adv_range = 1.0
        
        # Track position visits
        position_counts = {}
        for t in range(n_steps + 1):
            x, y, _ = self.positions[t]
            pos_key = (x, y)
            position_counts[pos_key] = position_counts.get(pos_key, 0) + 1
        
        # Draw path segments
        for t in range(n_steps):
            x1, y1, _ = self.positions[t]
            x2, y2, _ = self.positions[t + 1]
            
            # Skip if agent didn't move
            if x1 == x2 and y1 == y2:
                continue
            
            # Get advantage for color
            adv = advantages[t] if t < len(advantages) else 0
            
            # Determine color and alpha
            if adv > 0.01:
                color = 'green'
                alpha = min(0.8, 0.4 + abs(adv) / adv_range * 0.4)
            elif adv < -0.01:
                color = 'red'
                alpha = min(0.8, 0.4 + abs(adv) / adv_range * 0.4)
            else:
                color = 'gray'
                alpha = 0.4
            
            # Draw arrow
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle='->', mutation_scale=22,
                linewidth=2.5, color=color, alpha=alpha, zorder=3
            )
            ax.add_patch(arrow)
        
        # Smart timestep labeling: show more labels for better tracking
        total_steps = n_steps + 1
        # Show more labels: aim for 12-15 labels instead of 8
        label_frequency = max(1, total_steps // 15)
        
        labeled_positions = set()
        
        for t in range(0, total_steps, label_frequency):
            x, y, _ = self.positions[t]
            pos_key = (x, y)
            
            # Skip if already labeled
            if pos_key in labeled_positions:
                continue
            
            labeled_positions.add(pos_key)
            
            # Draw circle background
            circle = Circle(
                (x, y), 0.20,
                facecolor='white', edgecolor='black',
                linewidth=1.5, zorder=4
            )
            ax.add_patch(circle)
            
            # Add timestep number
            ax.text(
                x, y, str(t),
                ha='center', va='center',
                fontsize=9, fontweight='bold',
                color='black', zorder=5
            )
        
        # Always label START (timestep 0)
        if n_steps > 0:
            x_start, y_start, _ = self.positions[0]
            if (x_start, y_start) not in labeled_positions:
                circle = Circle(
                    (x_start, y_start), 0.22,
                    facecolor='cyan', edgecolor='blue',
                    linewidth=2, zorder=4
                )
                ax.add_patch(circle)
                ax.text(
                    x_start, y_start, '0',
                    ha='center', va='center',
                    fontsize=10, fontweight='bold',
                    color='darkblue', zorder=5
                )
        
        # Always label END
        if n_steps > 0:
            x_end, y_end, _ = self.positions[n_steps]
            circle = Circle(
                (x_end, y_end), 0.26,
                facecolor='gold', edgecolor='darkorange',
                linewidth=2.5, zorder=4
            )
            ax.add_patch(circle)
            ax.text(
                x_end, y_end, str(n_steps),
                ha='center', va='center',
                fontsize=10, fontweight='bold',
                color='darkred', zorder=5
            )
    
    def _draw_info_panel(self, ax):
        """Draw info panel with formulas and legend."""
        
        ax.axis('off')
        
        # Title
        ax.text(
            0.5, 0.98,
            'PPO Algorithm Components',
            transform=ax.transAxes,
            fontsize=14, fontweight='bold',
            ha='center', va='top'
        )
        
        # Formulas
        formula_text = (
            "GAE ADVANTAGE:\n\n"
            "Â_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...\n\n"
            "where:\n"
            "  δ_t = r_t + γV(s_{t+1}) - V(s_t)\n\n"
            f"Parameters:\n"
            f"  γ = {self.data.get('gamma', 0.99)}\n"
            f"  λ = {self.data.get('gae_lambda', 0.95)}\n"
            f"  ε = {self.data.get('clip_range', 0.2)}\n\n"
            f"PPO LOSS COMPONENTS:\n"
            f"L = L^CLIP - c₁·L^VF + c₂·S\n"
            f"where S = entropy (exploration)\n"
            f"  c₂ (ent_coef) = {self.data.get('ent_coef', 0.01)}\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            "GRID COLORING:\n\n"
            "• RED cells:\n"
            "  Far from goal\n"
            "  → NEGATIVE reward\n\n"
            "• YELLOW cells:\n"
            "  Medium distance\n"
            "  → Near-zero reward\n\n"
            "• GREEN cells:\n"
            "  Close to goal\n"
            "  → POSITIVE reward\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            "PATH COLOR CODING:\n\n"
            "• Green arrows:\n"
            "  Positive advantage (Â > 0)\n"
            "  → Good actions\n\n"
            "• Red arrows:\n"
            "  Negative advantage (Â < 0)\n"
            "  → Bad actions\n\n"
            "• Gray arrows:\n"
            "  Neutral (Â ≈ 0)\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            f"TRAJECTORY INFO:\n\n"
            f"Timesteps: {len(self.positions) - 1}\n"
            f"Grid size: {self.grid_size}×{self.grid_size}\n"
            f"Iteration: {self.iteration}"
        )
        
        ax.text(
            0.05, 0.90,
            formula_text,
            transform=ax.transAxes,
            fontsize=10, family='monospace',
            verticalalignment='top',
            bbox=dict(
                boxstyle='round,pad=1',
                facecolor='wheat',
                alpha=0.3,
                edgecolor='gray',
                linewidth=1.5
            )
        )


def visualize_trajectory(json_file, output_dir=None):
    """Create focused grid trajectory visualization."""
    
    print("=" * 60)
    print("Grid Trajectory Visualization")
    print("=" * 60)
    print(f"Loading: {json_file}")
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(json_file), "grid_plots")
    
    os.makedirs(output_dir, exist_ok=True)
    
    visualizer = GridTrajectoryVisualizer(data, output_dir)
    output_path = visualizer.create_grid_visualization()
    
    if output_path:
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print(f"Grid visualization saved to: {output_path}")
        print("\nFeatures:")
        print("  ✓ No overlapping timesteps")
        print("  ✓ Formulas outside grid panel")
        print("  ✓ Actual START/GOAL positions")
        print("  ✓ Color-coded by advantage")
        print("  ✓ Clean, presentation-ready")
        print("=" * 60)
    
    return output_path


def visualize_all_iterations(log_dir="logs/quick_demo", output_dir=None):
    """Visualize grid trajectories for all iterations."""
    
    import glob
    
    log_dir = os.path.abspath(log_dir)
    json_files = sorted(glob.glob(os.path.join(log_dir, "iteration_*.json")))
    
    if not json_files:
        print(f"No iteration files found in {log_dir}")
        return
    
    print(f"\nFound {len(json_files)} iteration(s)")
    print("=" * 60)
    
    if output_dir is None:
        output_dir = os.path.join(log_dir, "grid_plots")
    
    outputs = []
    for json_file in json_files:
        print(f"\nProcessing: {os.path.basename(json_file)}")
        output = visualize_trajectory(json_file, output_dir)
        if output:
            outputs.append(output)
    
    print("\n" + "=" * 60)
    print(f"ALL VISUALIZATIONS COMPLETE!")
    print("=" * 60)
    print(f"\n{len(outputs)} grid plots saved to: {output_dir}")
    print("\n✓ Use these in your presentation!")
    print("=" * 60)
    
    return outputs


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Create focused grid trajectory visualizations"
    )
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo",
                        help="Directory containing iteration JSON files")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for grid plots")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Visualize specific iteration only")
    
    args = parser.parse_args()
    
    if args.iteration:
        json_file = os.path.join(args.log_dir, f"iteration_{args.iteration}.json")
        visualize_trajectory(json_file, args.output)
    else:
        visualize_all_iterations(args.log_dir, args.output)
