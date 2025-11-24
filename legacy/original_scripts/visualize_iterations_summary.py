"""
Summarize PPO quick-demo iterations on a single canvas.

Shows where each iteration ended on the grid and plots how diagnostics such as
mean advantage and clip fraction evolve across iterations.
"""

import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class IterationSummaryVisualizer:
    def __init__(self, iteration_data_list, output_dir="logs/quick_demo/visualizations_summary"):
        self.iterations = sorted(iteration_data_list, key=lambda d: d["iteration"])
        if not self.iterations:
            raise ValueError("No iteration data provided.")
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.grid_size = 8
        self.goal_pos = tuple(self.iterations[0].get("goal_pos", (6, 6)))

    def create_summary(self):
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.28)

        fig.suptitle("PPO Iteration Summary - Trajectories & Metrics", fontsize=18, fontweight="bold")

        ax_grid = fig.add_subplot(gs[0, 0])
        self._draw_iteration_endpoints(ax_grid)

        ax_adv = fig.add_subplot(gs[0, 1])
        self._plot_metric(ax_adv, self._compute_mean_advantages(), "Mean Advantage per Iteration", ylabel="Mean Â_t")

        ax_clip = fig.add_subplot(gs[1, 0])
        self._plot_metric(ax_clip, self._compute_clip_fractions(), "Clip Fraction per Iteration", ylabel="fraction")
        ax_clip.axhline(0.0, color="gray", linewidth=0.5)

        ax_reward = fig.add_subplot(gs[1, 1])
        self._plot_metric(ax_reward, self._compute_mean_rewards(), "Mean Step Reward per Iteration", ylabel="Mean r_t")

        output_path = os.path.join(self.output_dir, "iteration_summary.png")
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved: {output_path}")
        return output_path

    # --- Grid plotting ---
    def _draw_iteration_endpoints(self, ax):
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        goal_x, goal_y = self.goal_pos
        max_dist = np.sqrt((self.grid_size - 1) ** 2 * 2)
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                dist = np.sqrt((x - goal_x) ** 2 + (y - goal_y) ** 2)
                color = plt.cm.RdYlGn_r(dist / max_dist)
                rect = patches.Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=color, edgecolor="none", alpha=0.5)
                ax.add_patch(rect)

        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color="gray", linewidth=0.6, alpha=0.3)
            ax.axvline(i - 0.5, color="gray", linewidth=0.6, alpha=0.3)

        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title("Iteration Endpoints on Grid", fontsize=14, fontweight="bold")

        goal_rect = patches.Rectangle((goal_x - 0.5, goal_y - 0.5), 1, 1, linewidth=3, edgecolor="darkgreen",
                                      facecolor="lightgreen", alpha=0.45)
        ax.add_patch(goal_rect)
        ax.text(goal_x, goal_y, "GOAL", ha="center", va="center", color="darkgreen", fontsize=12, fontweight="bold")

        cell_to_iters = {}
        for entry in self.iterations:
            positions = entry.get("positions", [])
            if not positions:
                continue
            idx = min(len(positions) - 1, entry.get("n_steps", 1))
            x, y, _ = positions[idx]
            cell_to_iters.setdefault((x, y), []).append(entry["iteration"])

        goal_hits_total = 0
        for entry in self.iterations:
            goal_hits_total += self._count_goal_hits(entry.get("positions", []))

        for (x, y), iters in cell_to_iters.items():
            offsets = self._offset_points(len(iters))
            for iter_num, (dx, dy) in zip(iters, offsets):
                cx, cy = x + dx, y + dy
                circle = plt.Circle((cx, cy), 0.18, color="white", ec="black", lw=1, alpha=0.95)
                ax.add_patch(circle)
                ax.text(cx, cy, str(iter_num), ha="center", va="center", fontsize=7, fontweight="bold")

        ax.text(
            goal_x, goal_y - 0.6,
            f"{goal_hits_total} goal hit(s)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="darkgreen",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="darkgreen")
        )

    def _offset_points(self, count):
        if count == 1:
            return [(0.0, 0.0)]
        radius = 0.25
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        return [(radius * np.cos(a), radius * np.sin(a)) for a in angles]

    def _count_goal_hits(self, positions):
        if not positions:
            return 0
        goal = self.goal_pos
        return sum(1 for (x, y, _) in positions if (x, y) == goal)

    # --- Metrics helpers ---
    def _compute_mean_advantages(self):
        data = []
        for entry in self.iterations:
            adv = [s.get("advantage", 0.0) for s in entry.get("steps", [])]
            data.append((entry["iteration"], np.mean(adv) if adv else 0.0))
        return data

    def _compute_clip_fractions(self):
        data = []
        for entry in self.iterations:
            ratios = entry.get("policy_ratios", [])
            if ratios:
                fraction = sum(r["is_clipped"] for r in ratios) / len(ratios)
            else:
                fraction = 0.0
            data.append((entry["iteration"], fraction))
        return data

    def _compute_mean_rewards(self):
        data = []
        for entry in self.iterations:
            rewards = [s.get("reward", 0.0) for s in entry.get("steps", [])]
            data.append((entry["iteration"], np.mean(rewards) if rewards else 0.0))
        return data

    def _plot_metric(self, ax, data, title, ylabel="value"):
        iterations = [d[0] for d in data]
        values = [d[1] for d in data]
        ax.plot(iterations, values, marker="o", linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)


def load_iterations(log_dir, max_iters=None):
    files = sorted(
        [f for f in os.listdir(log_dir) if f.startswith("iteration_") and f.endswith(".json")],
        key=lambda name: int(name.split("_")[1].split(".")[0])
    )
    if max_iters:
        files = files[:max_iters]

    iterations = []
    for filename in files:
        path = os.path.join(log_dir, filename)
        with open(path, "r") as f:
            iterations.append(json.load(f))
    return iterations


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Summarize PPO iterations across time.")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo", help="Directory with iteration_*.json files")
    parser.add_argument("--max-iters", type=int, default=20, help="Number of iterations to include (sorted order)")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override for output directory")
    args = parser.parse_args()

    iterations = load_iterations(args.log_dir, max_iters=args.max_iters)
    output_dir = args.output_dir or os.path.join(args.log_dir, "visualizations_summary")
    viz = IterationSummaryVisualizer(iterations, output_dir=output_dir)
    viz.create_summary()


if __name__ == "__main__":
    main()
