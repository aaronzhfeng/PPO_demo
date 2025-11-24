"""
Visualize PPO training on the actual grid with agent trajectory.
Shows the real path the agent took with PPO formulas overlaid.

Perfect for educational presentations - shows algorithm mechanics, not performance.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch


class GridDemoVisualizer:
    """Visualize PPO iterations on actual grid with real agent positions."""
    
    # Direction mappings (MiniGrid convention)
    DIRECTIONS = {
        0: '→',  # Right
        1: '↓',  # Down
        2: '←',  # Left
        3: '↑',  # Up
    }
    
    DIR_VECTORS = {
        0: (1, 0),   # Right
        1: (0, -1),  # Down
        2: (-1, 0),  # Left
        3: (0, 1),   # Up
    }
    
    def __init__(self, iteration_data, output_dir="visualizations/grid_demo"):
        self.data = iteration_data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.iteration = iteration_data["iteration"]
        self.n_steps = iteration_data["n_steps"]
        self.gamma = iteration_data["gamma"]
        self.gae_lambda = iteration_data["gae_lambda"]
        self.clip_range = iteration_data["clip_range"]
        self.steps = iteration_data["steps"]
        self.positions = iteration_data.get("positions", [])
        self.policy_ratios = iteration_data.get("policy_ratios", [])
        
        # Grid size (8x8 for Empty environment)
        self.grid_size = 8
        
    def create_complete_visualization(self):
        """Create comprehensive visualization showing algorithm on real grid."""
        
        print(f"\nCreating visualization for iteration {self.iteration}...")
        
        # Create main figure with grid trajectory
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)
        
        fig.suptitle(
            f"PPO Training Procedure - Iteration {self.iteration}\n"
            f"Illustrating Algorithm Mechanics (Not Agent Performance)",
            fontsize=16, fontweight='bold'
        )
        
        # Row 1: Grid with trajectory + Rewards + Values
        ax_grid = fig.add_subplot(gs[0:2, 0])
        self._draw_grid_with_trajectory(ax_grid)
        
        ax_rewards = fig.add_subplot(gs[0, 1])
        self._draw_rewards(ax_rewards)
        
        ax_values = fig.add_subplot(gs[0, 2])
        self._draw_values(ax_values)
        
        # Row 2: TD errors + Advantages
        ax_td = fig.add_subplot(gs[1, 1])
        self._draw_td_errors(ax_td)
        
        ax_adv = fig.add_subplot(gs[1, 2])
        self._draw_advantages(ax_adv)
        
        # Row 3: Formulas + Ratios + Statistics
        ax_formulas = fig.add_subplot(gs[2, 0])
        self._draw_formulas(ax_formulas)
        
        ax_ratios = fig.add_subplot(gs[2, 1])
        self._draw_ratios(ax_ratios)
        
        ax_stats = fig.add_subplot(gs[2, 2])
        self._draw_statistics(ax_stats)
        
        # Save
        output_path = os.path.join(self.output_dir, f"iteration_{self.iteration}_complete.png")
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"✓ Saved: {output_path}")
        
        return output_path
    
    def _draw_grid_with_trajectory(self, ax):
        """Draw the actual grid with agent's trajectory."""
        
        # Set up grid
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # MiniGrid has (0,0) at top-left
        
        # Draw grid lines
        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)
            ax.axvline(i - 0.5, color='gray', linewidth=0.5, alpha=0.5)
        
        # Mark start (bottom-left in MiniGrid-Empty-8x8)
        start_rect = patches.Rectangle((0.5, self.grid_size - 1.5), 1, 1, 
                                      linewidth=2, edgecolor='blue', 
                                      facecolor='lightblue', alpha=0.3)
        ax.add_patch(start_rect)
        ax.text(1, self.grid_size - 1, 'START', ha='center', va='center',
               fontsize=10, fontweight='bold', color='blue')
        
        # Mark goal (top-right in MiniGrid-Empty-8x8)
        goal_rect = patches.Rectangle((self.grid_size - 1.5, 0.5), 1, 1,
                                     linewidth=2, edgecolor='green',
                                     facecolor='lightgreen', alpha=0.3)
        ax.add_patch(goal_rect)
        ax.text(self.grid_size - 1, 1, 'GOAL', ha='center', va='center',
               fontsize=10, fontweight='bold', color='green')
        
        # Draw agent trajectory
        if self.positions and len(self.positions) > 1:
            # Color code by advantages
            advantages = [s.get('advantage', 0) for s in self.steps]
            
            for i in range(len(self.positions) - 1):
                if i >= len(self.steps):
                    break
                
                x1, y1, dir1 = self.positions[i]
                x2, y2, dir2 = self.positions[i + 1]
                
                # Color based on advantage
                adv = advantages[i] if i < len(advantages) else 0
                if adv > 0:
                    color = 'green'
                    alpha = min(0.8, 0.3 + abs(adv) * 0.5)
                elif adv < 0:
                    color = 'red'
                    alpha = min(0.8, 0.3 + abs(adv) * 0.5)
                else:
                    color = 'gray'
                    alpha = 0.3
                
                # Draw arrow from position i to i+1
                arrow = FancyArrowPatch(
                    (x1, y1), (x2, y2),
                    arrowstyle='->', mutation_scale=20,
                    linewidth=2, color=color, alpha=alpha,
                    zorder=2
                )
                ax.add_patch(arrow)
                
                # Add step number
                ax.text(x1, y1, str(i), ha='center', va='center',
                       fontsize=7, color='black', 
                       bbox=dict(boxstyle='circle', facecolor='white', 
                                edgecolor='black', alpha=0.7),
                       zorder=3)
        
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.set_xlabel('X Position', fontsize=10)
        ax.set_ylabel('Y Position', fontsize=10)
        ax.set_title(
            'Agent Trajectory on Grid\n'
            '(Green = Positive Advantage, Red = Negative)',
            fontsize=11, fontweight='bold'
        )
        
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='green', lw=2, label='Good actions (Â > 0)'),
            Line2D([0], [0], color='red', lw=2, label='Bad actions (Â < 0)'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=8)
    
    def _draw_rewards(self, ax):
        """Draw rewards over trajectory."""
        times = [s['t'] for s in self.steps]
        rewards = [s['reward'] for s in self.steps]
        
        ax.bar(times, rewards, color='steelblue', alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax.set_xlabel('Time Step', fontsize=9)
        ax.set_ylabel('Reward r_t', fontsize=9)
        ax.set_title('Step 1: Collect Rewards', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def _draw_values(self, ax):
        """Draw value predictions."""
        times = [s['t'] for s in self.steps]
        values = [s['value'] for s in self.steps]
        
        ax.plot(times, values, 'o-', color='orange', linewidth=2, markersize=4)
        ax.set_xlabel('Time Step', fontsize=9)
        ax.set_ylabel('Value V(s_t)', fontsize=9)
        ax.set_title('Value Function Predictions', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    def _draw_td_errors(self, ax):
        """Draw TD errors."""
        times = [s['t'] for s in self.steps]
        td_errors = [s.get('td_error', 0) for s in self.steps]
        colors = ['green' if td >= 0 else 'red' for td in td_errors]
        
        ax.bar(times, td_errors, color=colors, alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Time Step', fontsize=9)
        ax.set_ylabel('TD Error δ_t', fontsize=9)
        ax.set_title(
            'Step 2: Compute TD Errors\nδ_t = r_t + γV(s_t+1) - V(s_t)',
            fontsize=10, fontweight='bold'
        )
        ax.grid(True, alpha=0.3)
    
    def _draw_advantages(self, ax):
        """Draw advantages."""
        times = [s['t'] for s in self.steps]
        advantages = [s.get('advantage', 0) for s in self.steps]
        colors = ['green' if adv >= 0 else 'red' for adv in advantages]
        
        ax.bar(times, advantages, color=colors, alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Time Step', fontsize=9)
        ax.set_ylabel('Advantage Â_t', fontsize=9)
        ax.set_title(
            f'Step 3: Compute Advantages (GAE λ={self.gae_lambda})\n'
            'Â_t = δ_t + (γλ)δ_t+1 + (γλ)²δ_t+2 + ...',
            fontsize=10, fontweight='bold'
        )
        ax.grid(True, alpha=0.3)
    
    def _draw_formulas(self, ax):
        """Display key PPO formulas."""
        ax.axis('off')
        
        formulas = f"""
        PPO TRAINING FORMULAS
        
        1. TD Error:
           δ_t = r_t + γV(s_t+1) - V(s_t)
        
        2. GAE Advantage:
           Â_t = Σ(γλ)^l δ_t+l
        
        3. Policy Ratio:
           r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
        
        4. Clipped Objective:
           L^CLIP = E[min(r_t·Â_t, clip(r_t, 1-ε, 1+ε)·Â_t)]
        
        Current Parameters:
        • γ (gamma) = {self.gamma}
        • λ (lambda) = {self.gae_lambda}
        • ε (clip_range) = {self.clip_range}
        """
        
        ax.text(0.05, 0.95, formulas, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    def _draw_ratios(self, ax):
        """Draw policy ratios with clipping."""
        if not self.policy_ratios:
            ax.text(0.5, 0.5, 'Policy ratios\nnot available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.axis('off')
            return
        
        n_show = min(len(self.steps), len(self.policy_ratios))
        times = list(range(n_show))
        ratios = [self.policy_ratios[i]['ratio'] for i in range(n_show)]
        ratios_clipped = [self.policy_ratios[i]['ratio_clipped'] for i in range(n_show)]
        
        ax.plot(times, ratios, 'o-', label='Original r_t(θ)',
               color='blue', markersize=5, alpha=0.7)
        ax.plot(times, ratios_clipped, 's-', label='Clipped',
               color='red', markersize=4, alpha=0.7)
        
        # Clipping bounds
        ax.axhline(y=1-self.clip_range, color='orange', linestyle='--',
                  linewidth=2, alpha=0.7)
        ax.axhline(y=1+self.clip_range, color='orange', linestyle='--',
                  linewidth=2, alpha=0.7)
        ax.axhline(y=1.0, color='gray', linestyle=':', linewidth=1)
        
        # Mark clipped points
        clipped_idx = [i for i in range(n_show) if self.policy_ratios[i]['is_clipped']]
        if clipped_idx:
            clipped_ratios = [ratios[i] for i in clipped_idx]
            ax.scatter(clipped_idx, clipped_ratios, c='red', s=100,
                      marker='x', linewidths=3, label='Clipped', zorder=5)
        
        ax.set_xlabel('Time Step', fontsize=9)
        ax.set_ylabel('Policy Ratio r_t(θ)', fontsize=9)
        ax.set_title(
            f'Step 4: Policy Ratios & Clipping\n'
            f'Clip to [{1-self.clip_range:.2f}, {1+self.clip_range:.2f}]',
            fontsize=10, fontweight='bold'
        )
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def _draw_statistics(self, ax):
        """Display summary statistics."""
        ax.axis('off')
        
        # Compute stats
        avg_reward = np.mean([s['reward'] for s in self.steps])
        avg_advantage = np.mean([s.get('advantage', 0) for s in self.steps])
        avg_td = np.mean([s.get('td_error', 0) for s in self.steps])
        
        n_clipped = 0
        if self.policy_ratios:
            n_clipped = sum(1 for r in self.policy_ratios if r['is_clipped'])
        
        stats_text = f"""
        ITERATION {self.iteration} STATISTICS
        
        Trajectory:
        • Steps logged: {self.n_steps}
        • Avg reward: {avg_reward:.3f}
        • Avg advantage: {avg_advantage:.3f}
        • Avg TD error: {avg_td:.3f}
        
        Policy Update:
        • Clipped steps: {n_clipped}/{len(self.policy_ratios)}
        • Clip range: ε = {self.clip_range}
        
        Purpose: Illustrate PPO algorithm
        mechanics, not achieve good agent
        performance.
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))


def visualize_all_iterations(log_dir="logs/quick_demo", output_dir=None):
    """
    Load and visualize all iterations from quick demo.
    
    Args:
        log_dir: Directory containing iteration JSON files
        output_dir: Output directory for visualizations
    """
    
    if output_dir is None:
        output_dir = os.path.join(log_dir, "visualizations")
    
    print("=" * 60)
    print("Visualizing Grid-Based PPO Demo")
    print("=" * 60)
    print(f"Loading from: {log_dir}")
    print(f"Output to: {output_dir}")
    
    # Find all iteration files
    iteration_files = sorted([
        f for f in os.listdir(log_dir)
        if f.startswith("iteration_") and f.endswith(".json")
    ])
    
    if not iteration_files:
        print(f"\n✗ No iteration files found in {log_dir}")
        return
    
    print(f"\nFound {len(iteration_files)} iteration(s)")
    
    # Visualize each iteration
    for iter_file in iteration_files:
        file_path = os.path.join(log_dir, iter_file)
        print(f"\nProcessing: {iter_file}")
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        visualizer = GridDemoVisualizer(data, output_dir)
        visualizer.create_complete_visualization()
    
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE!")
    print("=" * 60)
    print(f"\nAll visualizations saved to: {output_dir}")
    print("\nUse these in your presentation to show:")
    print("  1. Actual agent trajectory on the grid")
    print("  2. How PPO formulas are computed step-by-step")
    print("  3. Where clipping occurs in practice")
    print("  4. Connection between theory and implementation")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Visualize grid-based PPO demo"
    )
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo",
                        help="Directory containing iteration logs")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for visualizations")
    
    args = parser.parse_args()
    
    visualize_all_iterations(args.log_dir, args.output)

