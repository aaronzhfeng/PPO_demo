"""
Visualization script for PPO trajectory data.
Based on guide_2.md - Creates multi-panel animations showing PPO's inner workings.

Generates visualizations showing:
1. Trajectory collection
2. Value predictions and TD errors
3. GAE advantages
4. Policy ratios and clipping
5. Comparison of PG vs PPO updates
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import imageio


class PPOVisualizer:
    """Creates educational visualizations of PPO iterations."""
    
    def __init__(self, trajectory_data, output_dir="visualizations"):
        """
        Args:
            trajectory_data: Dictionary loaded from trajectory JSON file
            output_dir: Directory to save visualization outputs
        """
        self.data = trajectory_data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Extract key parameters
        self.iteration = trajectory_data["iteration"]
        self.n_steps = trajectory_data["n_steps"]
        self.gamma = trajectory_data["gamma"]
        self.gae_lambda = trajectory_data["gae_lambda"]
        self.clip_range = trajectory_data["clip_range"]
        self.steps = trajectory_data["steps"]
        self.policy_ratios = trajectory_data.get("policy_ratios", [])
        
        # Limit to first 20 steps for clarity in plots
        self.display_steps = min(20, len(self.steps))
        
    def create_all_frames(self):
        """Generate all visualization frames."""
        print(f"\nCreating visualizations for iteration {self.iteration}...")
        
        frames = []
        
        # Frame 1: Trajectory collection
        print("  Frame 1: Trajectory collection")
        frame1 = self.create_frame1_trajectory()
        frames.append(frame1)
        
        # Frame 2: TD errors
        print("  Frame 2: Value predictions and TD errors")
        frame2 = self.create_frame2_td_errors()
        frames.append(frame2)
        
        # Frame 3: GAE advantages
        print("  Frame 3: GAE advantages")
        frame3 = self.create_frame3_advantages()
        frames.append(frame3)
        
        # Frame 4: Policy ratios and clipping
        print("  Frame 4: Policy ratios and clipping")
        frame4 = self.create_frame4_ratios()
        frames.append(frame4)
        
        # Create combined summary
        print("  Creating summary visualization")
        summary = self.create_summary_figure()
        frames.append(summary)
        
        # Save individual frames
        for i, frame in enumerate(frames, 1):
            output_path = os.path.join(self.output_dir, f"frame_{i}_iter_{self.iteration}.png")
            frame.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(frame)
            print(f"    Saved: {output_path}")
        
        print(f"\n✓ All frames saved to: {self.output_dir}")
        
        return frames
    
    def create_frame1_trajectory(self):
        """Frame 1: Trajectory collection."""
        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle(
            f"PPO Iteration {self.iteration} - Frame 1: Trajectory Collection",
            fontsize=16, fontweight='bold'
        )
        
        # Left: Simple grid visualization (placeholder since we don't have actual positions)
        ax_grid = fig.add_subplot(gs[:, 0])
        self._draw_simple_grid(ax_grid)
        ax_grid.set_title("Grid World Trajectory\n(Agent path under π_old)", fontsize=12)
        
        # Top-right: Trajectory table
        ax_table = fig.add_subplot(gs[0, 1])
        self._draw_trajectory_table(ax_table, columns=['t', 'a_t', 'r_t'])
        ax_table.set_title("Collected Data", fontsize=12)
        
        # Bottom-right: Rewards over time
        ax_rewards = fig.add_subplot(gs[1, 1])
        times = [s['t'] for s in self.steps[:self.display_steps]]
        rewards = [s['reward'] for s in self.steps[:self.display_steps]]
        ax_rewards.bar(times, rewards, color='steelblue', alpha=0.7)
        ax_rewards.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax_rewards.set_xlabel('Time Step (t)', fontsize=10)
        ax_rewards.set_ylabel('Reward r_t', fontsize=10)
        ax_rewards.set_title('Rewards per Step', fontsize=12)
        ax_rewards.grid(True, alpha=0.3)
        
        # Caption
        fig.text(
            0.5, 0.02,
            "Step 1: Run policy π_old for T steps, collect (s_t, a_t, r_t)",
            ha='center', fontsize=11, style='italic'
        )
        
        return fig
    
    def create_frame2_td_errors(self):
        """Frame 2: Value predictions and TD errors."""
        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle(
            f"PPO Iteration {self.iteration} - Frame 2: TD Errors (δ_t)",
            fontsize=16, fontweight='bold'
        )
        
        # Left: Grid (same as before)
        ax_grid = fig.add_subplot(gs[:, 0])
        self._draw_simple_grid(ax_grid)
        ax_grid.set_title("Grid World Trajectory", fontsize=12)
        
        # Top-right: Table with values and TD errors
        ax_table = fig.add_subplot(gs[0, 1])
        self._draw_trajectory_table(ax_table, columns=['t', 'r_t', 'V(s_t)', 'δ_t'])
        ax_table.set_title("Value Predictions & TD Errors", fontsize=12)
        
        # Bottom-right: TD errors plot
        ax_td = fig.add_subplot(gs[1, 1])
        times = [s['t'] for s in self.steps[:self.display_steps]]
        td_errors = [s.get('td_error', 0) for s in self.steps[:self.display_steps]]
        colors = ['green' if td >= 0 else 'red' for td in td_errors]
        ax_td.bar(times, td_errors, color=colors, alpha=0.7)
        ax_td.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax_td.set_xlabel('Time Step (t)', fontsize=10)
        ax_td.set_ylabel('TD Error δ_t', fontsize=10)
        ax_td.set_title('TD Errors: δ_t = r_t + γV(s_t+1) - V(s_t)', fontsize=12)
        ax_td.grid(True, alpha=0.3)
        
        # Caption with formula
        fig.text(
            0.5, 0.02,
            r"Compute TD errors: $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$",
            ha='center', fontsize=11, style='italic'
        )
        
        return fig
    
    def create_frame3_advantages(self):
        """Frame 3: GAE advantages."""
        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle(
            f"PPO Iteration {self.iteration} - Frame 3: GAE Advantages",
            fontsize=16, fontweight='bold'
        )
        
        # Left: Grid
        ax_grid = fig.add_subplot(gs[:, 0])
        self._draw_simple_grid(ax_grid)
        ax_grid.set_title("Grid World Trajectory", fontsize=12)
        
        # Top-right: Table with advantages
        ax_table = fig.add_subplot(gs[0, 1])
        self._draw_trajectory_table(ax_table, columns=['t', 'δ_t', 'Â_t'])
        ax_table.set_title("Advantages via GAE", fontsize=12)
        
        # Bottom-right: Advantages plot
        ax_adv = fig.add_subplot(gs[1, 1])
        times = [s['t'] for s in self.steps[:self.display_steps]]
        advantages = [s.get('advantage', 0) for s in self.steps[:self.display_steps]]
        colors = ['green' if adv >= 0 else 'red' for adv in advantages]
        ax_adv.bar(times, advantages, color=colors, alpha=0.7)
        ax_adv.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax_adv.set_xlabel('Time Step (t)', fontsize=10)
        ax_adv.set_ylabel('Advantage Â_t', fontsize=10)
        ax_adv.set_title(f'GAE Advantages (λ={self.gae_lambda})', fontsize=12)
        ax_adv.grid(True, alpha=0.3)
        
        # Caption with formula
        fig.text(
            0.5, 0.02,
            r"Step 2: Compute advantages via GAE: $\hat{A}_t = \delta_t + (\gamma\lambda)\delta_{t+1} + (\gamma\lambda)^2\delta_{t+2} + ...$",
            ha='center', fontsize=11, style='italic'
        )
        
        return fig
    
    def create_frame4_ratios(self):
        """Frame 4: Policy ratios and clipping."""
        fig = plt.figure(figsize=(14, 8))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle(
            f"PPO Iteration {self.iteration} - Frame 4: Policy Ratios & Clipping",
            fontsize=16, fontweight='bold'
        )
        
        # Left: Grid
        ax_grid = fig.add_subplot(gs[:, 0])
        self._draw_simple_grid(ax_grid)
        ax_grid.set_title("Grid World Trajectory", fontsize=12)
        
        # Top-right: Table with ratios
        ax_table = fig.add_subplot(gs[0, 1])
        self._draw_ratio_table(ax_table)
        ax_table.set_title("Policy Ratios", fontsize=12)
        
        # Bottom-right: Ratios plot with clipping
        ax_ratios = fig.add_subplot(gs[1, 1])
        self._draw_clipping_plot(ax_ratios)
        
        # Caption
        fig.text(
            0.5, 0.02,
            f"Step 3: Compute ratios r_t(θ) = π_θ / π_old and clip to [{1-self.clip_range:.2f}, {1+self.clip_range:.2f}]",
            ha='center', fontsize=11, style='italic'
        )
        
        return fig
    
    def create_summary_figure(self):
        """Create a comprehensive summary figure."""
        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.4)
        
        fig.suptitle(
            f"PPO Iteration {self.iteration} - Complete Summary",
            fontsize=18, fontweight='bold'
        )
        
        # Row 1: Rewards, Values, TD Errors
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_line(ax1, 'reward', 'Rewards r_t', 'steelblue')
        
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_line(ax2, 'value', 'Value Predictions V(s_t)', 'orange')
        
        ax3 = fig.add_subplot(gs[0, 2])
        times = [s['t'] for s in self.steps[:self.display_steps]]
        td_errors = [s.get('td_error', 0) for s in self.steps[:self.display_steps]]
        colors = ['green' if td >= 0 else 'red' for td in td_errors]
        ax3.bar(times, td_errors, color=colors, alpha=0.7)
        ax3.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax3.set_title('TD Errors δ_t', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Time Step', fontsize=9)
        ax3.grid(True, alpha=0.3)
        
        # Row 2: Advantages, Returns, Actions
        ax4 = fig.add_subplot(gs[1, 0])
        advantages = [s.get('advantage', 0) for s in self.steps[:self.display_steps]]
        colors = ['green' if adv >= 0 else 'red' for adv in advantages]
        ax4.bar(times, advantages, color=colors, alpha=0.7)
        ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax4.set_title('Advantages Â_t', fontsize=11, fontweight='bold')
        ax4.set_xlabel('Time Step', fontsize=9)
        ax4.grid(True, alpha=0.3)
        
        ax5 = fig.add_subplot(gs[1, 1])
        self._plot_line(ax5, 'return', 'Returns R_t', 'purple')
        
        ax6 = fig.add_subplot(gs[1, 2])
        actions = [s['action'] for s in self.steps[:self.display_steps]]
        ax6.scatter(times, actions, c='darkgreen', s=50, alpha=0.7)
        ax6.set_title('Actions a_t', fontsize=11, fontweight='bold')
        ax6.set_xlabel('Time Step', fontsize=9)
        ax6.set_ylabel('Action', fontsize=9)
        ax6.set_yticks(range(max(actions) + 1))
        ax6.grid(True, alpha=0.3)
        
        # Row 3: Policy ratios and clipping visualization
        if self.policy_ratios:
            ax7 = fig.add_subplot(gs[2, :2])
            self._draw_clipping_plot(ax7, detailed=True)
            
            ax8 = fig.add_subplot(gs[2, 2])
            self._draw_clipping_stats(ax8)
        else:
            ax7 = fig.add_subplot(gs[2, :])
            ax7.text(
                0.5, 0.5,
                "Policy ratio data not available\n(requires re-evaluation with current policy)",
                ha='center', va='center', fontsize=12, style='italic'
            )
            ax7.axis('off')
        
        return fig
    
    def _draw_simple_grid(self, ax):
        """Draw a simple grid world representation."""
        # Simple 8x8 grid
        grid_size = 8
        
        # Draw grid
        for i in range(grid_size + 1):
            ax.plot([0, grid_size], [i, i], 'k-', linewidth=0.5)
            ax.plot([i, i], [0, grid_size], 'k-', linewidth=0.5)
        
        # Mark start (bottom-left)
        start_rect = patches.Rectangle((0, 0), 1, 1, linewidth=2, 
                                      edgecolor='blue', facecolor='lightblue')
        ax.add_patch(start_rect)
        ax.text(0.5, 0.5, 'S', ha='center', va='center', 
               fontsize=16, fontweight='bold', color='blue')
        
        # Mark goal (top-right)
        goal_rect = patches.Rectangle((grid_size-1, grid_size-1), 1, 1, linewidth=2,
                                     edgecolor='green', facecolor='lightgreen')
        ax.add_patch(goal_rect)
        ax.text(grid_size-0.5, grid_size-0.5, 'G', ha='center', va='center',
               fontsize=16, fontweight='bold', color='green')
        
        # Draw a sample path (for illustration)
        path_x = np.linspace(0.5, grid_size-0.5, min(10, self.n_steps))
        path_y = np.linspace(0.5, grid_size-0.5, min(10, self.n_steps))
        # Add some variation
        path_x += np.random.randn(len(path_x)) * 0.3
        path_y += np.random.randn(len(path_y)) * 0.3
        path_x = np.clip(path_x, 0.3, grid_size - 0.3)
        path_y = np.clip(path_y, 0.3, grid_size - 0.3)
        
        ax.plot(path_x, path_y, 'r-', linewidth=2, alpha=0.6, label='Agent path')
        ax.scatter(path_x[0], path_y[0], c='red', s=100, marker='o', 
                  edgecolor='darkred', linewidth=2, label='Start', zorder=5)
        ax.scatter(path_x[-1], path_y[-1], c='red', s=100, marker='*',
                  edgecolor='darkred', linewidth=2, label='End', zorder=5)
        
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect('equal')
        ax.legend(loc='upper left', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    
    def _draw_trajectory_table(self, ax, columns):
        """Draw a table showing trajectory data."""
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare data
        n_show = min(8, self.display_steps)  # Show first 8 steps in table
        table_data = []
        
        for i in range(n_show):
            step = self.steps[i]
            row = []
            for col in columns:
                if col == 't':
                    row.append(str(step['t']))
                elif col == 'a_t':
                    row.append(str(step['action']))
                elif col == 'r_t':
                    row.append(f"{step['reward']:.2f}")
                elif col == 'V(s_t)':
                    row.append(f"{step['value']:.3f}")
                elif col == 'δ_t':
                    row.append(f"{step.get('td_error', 0):.3f}")
                elif col == 'Â_t':
                    row.append(f"{step.get('advantage', 0):.3f}")
            table_data.append(row)
        
        # Create table
        table = ax.table(cellText=table_data, colLabels=columns,
                        cellLoc='center', loc='center',
                        colWidths=[0.15] * len(columns))
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Style header
        for i in range(len(columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(table_data) + 1):
            for j in range(len(columns)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
    
    def _draw_ratio_table(self, ax):
        """Draw table showing policy ratios."""
        ax.axis('tight')
        ax.axis('off')
        
        if not self.policy_ratios:
            ax.text(0.5, 0.5, "Ratio data not available", 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Prepare data
        n_show = min(8, len(self.policy_ratios))
        table_data = []
        
        for i in range(n_show):
            ratio_data = self.policy_ratios[i]
            table_data.append([
                str(i),
                f"{ratio_data['ratio']:.3f}",
                f"{ratio_data['ratio_clipped']:.3f}",
                "✓" if ratio_data['is_clipped'] else "✗"
            ])
        
        columns = ['t', 'r_t(θ)', 'clipped', 'Clipped?']
        table = ax.table(cellText=table_data, colLabels=columns,
                        cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Style
        for i in range(len(columns)):
            table[(0, i)].set_facecolor('#2196F3')
            table[(0, i)].set_text_props(weight='bold', color='white')
    
    def _draw_clipping_plot(self, ax, detailed=False):
        """Draw plot showing policy ratios and clipping."""
        if not self.policy_ratios:
            ax.text(0.5, 0.5, "Ratio data not available",
                   ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            return
        
        n_show = min(self.display_steps, len(self.policy_ratios))
        times = list(range(n_show))
        ratios = [self.policy_ratios[i]['ratio'] for i in range(n_show)]
        ratios_clipped = [self.policy_ratios[i]['ratio_clipped'] for i in range(n_show)]
        
        # Plot ratios
        ax.plot(times, ratios, 'o-', label='r_t(θ) original', 
               color='blue', markersize=6, alpha=0.7)
        ax.plot(times, ratios_clipped, 's-', label='r_t(θ) clipped',
               color='red', markersize=5, alpha=0.7)
        
        # Draw clipping boundaries
        ax.axhline(y=1-self.clip_range, color='orange', linestyle='--', 
                  linewidth=2, label=f'Clip bounds [{1-self.clip_range:.2f}, {1+self.clip_range:.2f}]')
        ax.axhline(y=1+self.clip_range, color='orange', linestyle='--', linewidth=2)
        ax.axhline(y=1.0, color='gray', linestyle=':', linewidth=1, alpha=0.5)
        
        # Highlight clipped points
        clipped_indices = [i for i in range(n_show) if self.policy_ratios[i]['is_clipped']]
        if clipped_indices:
            clipped_ratios = [ratios[i] for i in clipped_indices]
            ax.scatter(clipped_indices, clipped_ratios, c='red', s=100, 
                      marker='x', linewidths=3, label='Clipped points', zorder=5)
        
        ax.set_xlabel('Time Step (t)', fontsize=10)
        ax.set_ylabel('Policy Ratio r_t(θ)', fontsize=10)
        ax.set_title('Policy Ratios with PPO Clipping', fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
    
    def _draw_clipping_stats(self, ax):
        """Draw statistics about clipping."""
        ax.axis('off')
        
        if not self.policy_ratios:
            return
        
        n_total = len(self.policy_ratios)
        n_clipped = sum(1 for r in self.policy_ratios if r['is_clipped'])
        pct_clipped = 100 * n_clipped / n_total if n_total > 0 else 0
        
        ratios = [r['ratio'] for r in self.policy_ratios]
        mean_ratio = np.mean(ratios)
        std_ratio = np.std(ratios)
        
        stats_text = f"""
        Clipping Statistics:
        
        Total steps: {n_total}
        Clipped: {n_clipped} ({pct_clipped:.1f}%)
        
        Ratio statistics:
        Mean: {mean_ratio:.3f}
        Std: {std_ratio:.3f}
        
        Clip range: ε = {self.clip_range}
        Bounds: [{1-self.clip_range:.3f}, {1+self.clip_range:.3f}]
        """
        
        ax.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
               verticalalignment='center')
    
    def _plot_line(self, ax, key, title, color):
        """Helper to plot a simple line chart."""
        times = [s['t'] for s in self.steps[:self.display_steps]]
        values = [s.get(key, 0) for s in self.steps[:self.display_steps]]
        ax.plot(times, values, 'o-', color=color, linewidth=2, markersize=4)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Time Step', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)


def visualize_trajectory(json_file, output_dir=None):
    """
    Load trajectory data and create visualizations.
    
    Args:
        json_file: Path to trajectory JSON file
        output_dir: Directory for output (defaults to visualizations/)
    """
    
    print("=" * 60)
    print("PPO Trajectory Visualization")
    print("=" * 60)
    print(f"Loading: {json_file}")
    
    # Load data
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Set output directory
    if output_dir is None:
        base_dir = os.path.dirname(json_file)
        output_dir = os.path.join(base_dir, "..", "visualizations")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create visualizer
    visualizer = PPOVisualizer(data, output_dir)
    
    # Generate all visualizations
    visualizer.create_all_frames()
    
    print("\n" + "=" * 60)
    print("Visualization Complete!")
    print("=" * 60)
    print(f"Frames saved to: {output_dir}")
    print("\nUse these frames in your slides to explain:")
    print("  1. How PPO collects trajectories")
    print("  2. How TD errors are computed")
    print("  3. How GAE computes advantages")
    print("  4. How policy ratios are clipped")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Visualize PPO trajectory data"
    )
    parser.add_argument("--trajectory", type=str, required=True,
                        help="Path to trajectory JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for visualizations")
    
    args = parser.parse_args()
    
    visualize_trajectory(args.trajectory, args.output)

