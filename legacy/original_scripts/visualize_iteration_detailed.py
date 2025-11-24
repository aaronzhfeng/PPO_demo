"""
Detailed per-iteration visualization for PPO demos.

Keeps the rich grid trajectory panel from visualize_grid_demo.py but replaces
the textual info box with real per-timestep plots plus a formula summary that
shows how clipping affected the surrogate objective for that rollout.
"""

import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D


class DetailedIterationVisualizer:
    """Render a single PPO iteration with timestep-level diagnostics."""

    def __init__(self, iteration_data, output_dir="logs/quick_demo/visualizations_detailed"):
        self.data = iteration_data
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.iteration = iteration_data["iteration"]
        self.positions = iteration_data.get("positions", [])
        self.steps = iteration_data.get("steps", [])
        self.policy_ratios = iteration_data.get("policy_ratios", [])
        self.gamma = iteration_data.get("gamma", 0.99)
        self.gae_lambda = iteration_data.get("gae_lambda", 0.95)
        self.clip_range = iteration_data.get("clip_range", 0.2)
        self.grid_size = 8
        self.goal_pos = tuple(iteration_data.get("goal_pos", (6, 6)))

    def create_visualization(self):
        # Figure 1: trajectory + diagnostics
        fig = plt.figure(figsize=(22, 13))
        gs = fig.add_gridspec(4, 2, width_ratios=[2.2, 1], height_ratios=[1, 1, 1, 1], hspace=0.35, wspace=0.15)

        fig.suptitle(
            f"PPO Iteration {self.iteration} - Trajectory & Diagnostics",
            fontsize=18,
            fontweight="bold",
        )

        ax_grid = fig.add_subplot(gs[:, 0])
        self._draw_grid_with_trajectory(ax_grid)

        ax_adv = fig.add_subplot(gs[0, 1])
        self._plot_advantages(ax_adv)

        ax_ratio = fig.add_subplot(gs[1, 1])
        self._plot_policy_ratios(ax_ratio)

        ax_td = fig.add_subplot(gs[2, 1])
        self._plot_td_errors(ax_td)

        ax_value = fig.add_subplot(gs[3, 1])
        self._plot_values(ax_value)

        fig2 = plt.figure(figsize=(7.5, 12))
        gs2 = fig2.add_gridspec(1, 1)
        fig2.suptitle(
            f"PPO Iteration {self.iteration} - PPO Formulas",
            fontsize=18,
            fontweight="bold",
        )
        ax_formula = fig2.add_subplot(gs2[0])
        self._draw_formula_panel(ax_formula)

        output_path_main = os.path.join(self.output_dir, f"iteration_{self.iteration}_detailed.png")
        fig.savefig(output_path_main, dpi=200, bbox_inches="tight")
        plt.close(fig)

        output_path_formula = os.path.join(self.output_dir, f"iteration_{self.iteration}_formulas.png")
        fig2.savefig(output_path_formula, dpi=200, bbox_inches="tight")
        plt.close(fig2)

        print(f"✓ Saved: {output_path_main}")
        print(f"✓ Saved: {output_path_formula}")
        return output_path_main

    # --- Grid rendering copied/adapted from visualize_grid_demo.py ---
    def _draw_grid_with_trajectory(self, ax):
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect("equal")
        ax.invert_yaxis()

        goal_x, goal_y = self.goal_pos
        max_dist = np.sqrt((self.grid_size - 1) ** 2 * 2)
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                dist = np.sqrt((x - goal_x) ** 2 + (y - goal_y) ** 2)
                normalized_dist = dist / max_dist
                color = plt.cm.RdYlGn_r(normalized_dist)
                rect = patches.Rectangle(
                    (x - 0.5, y - 0.5), 1, 1,
                    facecolor=color, edgecolor="none", alpha=0.5, zorder=0
                )
                ax.add_patch(rect)

        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color="gray", linewidth=0.6, alpha=0.3)
            ax.axvline(i - 0.5, color="gray", linewidth=0.6, alpha=0.3)

        if self.positions:
            start_x, start_y, _ = self.positions[0]
            start_rect = patches.Rectangle(
                (start_x - 0.5, start_y - 0.5), 1, 1,
                linewidth=2, edgecolor="blue", facecolor="lightblue", alpha=0.35
            )
            ax.add_patch(start_rect)
            ax.text(start_x, start_y - 0.35, "START", ha="center", color="blue", fontsize=10, fontweight="bold")

        goal_rect = patches.Rectangle(
            (goal_x - 0.5, goal_y - 0.5), 1, 1,
            linewidth=3, edgecolor="darkgreen", facecolor="lightgreen", alpha=0.45
        )
        ax.add_patch(goal_rect)
        ax.text(goal_x, goal_y, "GOAL", ha="center", va="center", color="darkgreen", fontsize=12, fontweight="bold")

        advantages = [s.get("advantage", 0.0) for s in self.steps]

        for t in range(min(len(self.positions) - 1, len(self.steps))):
            x1, y1, _ = self.positions[t]
            x2, y2, _ = self.positions[t + 1]
            if x1 == x2 and y1 == y2:
                continue

            adv = advantages[t]
            if adv > 0.01:
                color = "green"
                alpha = min(0.85, 0.4 + abs(adv) * 0.05)
            elif adv < -0.01:
                color = "red"
                alpha = min(0.85, 0.4 + abs(adv) * 0.05)
            else:
                color = "gray"
                alpha = 0.4

            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="->", mutation_scale=18,
                linewidth=2.2, color=color, alpha=alpha, zorder=3
            )
            ax.add_patch(arrow)

            ax.text(
                x1, y1, str(t),
                ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="circle", facecolor="white", edgecolor="black", alpha=0.7),
            )

        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title("Actual Grid Trajectory\n(Green=Â>0, Red=Â<0)", fontsize=14, fontweight="bold")

        legend_elements = [
            Line2D([0], [0], color="green", lw=2, label="Positive advantage"),
            Line2D([0], [0], color="red", lw=2, label="Negative advantage"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

        # Highlight final state reached in this rollout
        if self.positions:
            end_index = min(len(self.positions) - 1, len(self.steps))
            x_end, y_end, _ = self.positions[end_index]
            end_circle = plt.Circle(
                (x_end, y_end), 0.3, color="gold", ec="black", lw=1.5, alpha=0.8, zorder=4
            )
            ax.add_patch(end_circle)
            ax.text(
                x_end, y_end, "END",
                ha="center", va="center", fontsize=8, fontweight="bold", color="black",
                zorder=5
            )

    # --- Plots for timestep variables ---
    def _plot_advantages(self, ax):
        times = [s["t"] for s in self.steps]
        advantages = [s.get("advantage", 0.0) for s in self.steps]
        ax.bar(times, advantages, color=["green" if a >= 0 else "red" for a in advantages], alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(r"Advantages $\hat{A}_t$ per timestep", fontsize=12)
        ax.set_xlabel("t")
        ax.set_ylabel("Â_t")
        ax.grid(True, alpha=0.3)

    def _plot_policy_ratios(self, ax):
        ratios = self.policy_ratios
        if not ratios:
            ax.text(0.5, 0.5, "Policy ratios unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            return

        times = list(range(len(ratios)))
        ratio_vals = [r["ratio"] for r in ratios]
        clipped_vals = [r["ratio_clipped"] for r in ratios]
        clipped_mask = [r["is_clipped"] for r in ratios]

        ax.plot(times, ratio_vals, label="r_t = π_new/π_old", color="tab:blue")
        ax.plot(times, clipped_vals, label="clip(r_t, 1-ε, 1+ε)", color="tab:orange", linestyle="--")
        ax.fill_between(
            times, [1 - self.clip_range] * len(times), [1 + self.clip_range] * len(times),
            color="gray", alpha=0.1, label="[1-ε, 1+ε]"
        )
        clipped_points = [ratio_vals[i] if clipped_mask[i] else np.nan for i in range(len(ratio_vals))]
        ax.scatter(times, clipped_points, color="red", label="Clipped", zorder=4, s=15)
        ax.set_title(r"Policy ratios $r_t = \pi_{\text{new}}/\pi_{\text{old}}$", fontsize=12)
        ax.set_xlabel("t")
        ax.set_ylabel("ratio")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_td_errors(self, ax):
        times = [s["t"] for s in self.steps]
        td_errors = [s.get("td_error", 0.0) for s in self.steps]
        ax.bar(times, td_errors, color=["green" if td >= 0 else "red" for td in td_errors], alpha=0.7)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(r"TD errors $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$", fontsize=12)
        ax.set_xlabel("t")
        ax.set_ylabel("δ_t")
        ax.grid(True, alpha=0.3)

    def _plot_values(self, ax):
        times = [s["t"] for s in self.steps]
        values = [s.get("value", 0.0) for s in self.steps]
        ax.plot(times, values, marker="o", linewidth=2, color="tab:purple", alpha=0.8)
        ax.set_title(r"Value predictions $V(s_t)$", fontsize=13)
        ax.set_xlabel("t")
        ax.set_ylabel(r"$V(s_t)$")
        ax.grid(True, alpha=0.3)

    def _draw_formula_panel(self, ax):
        ax.axis("off")
        ratios = self.policy_ratios
        advantages = [s.get("advantage", 0.0) for s in self.steps]
        n = min(len(ratios), len(advantages))
        metrics = {}
        if n > 0:
            ratios = ratios[:n]
            advantages = advantages[:n]
            ratio_vals = np.array([r["ratio"] for r in ratios])
            clipped_vals = np.array([r["ratio_clipped"] for r in ratios])
            adv = np.array(advantages)

            unclipped = ratio_vals * adv
            clipped = np.where(
                adv >= 0,
                np.minimum(ratio_vals * adv, clipped_vals * adv),
                np.maximum(ratio_vals * adv, clipped_vals * adv),
            )

            metrics = {
                "clip_count": sum(r["is_clipped"] for r in ratios),
                "n_ratios": n,
                "mean_unclipped": unclipped.mean(),
                "mean_clipped": clipped.mean(),
                "ratio_mean": ratio_vals.mean(),
                "ratio_max": ratio_vals.max(),
                "ratio_min": ratio_vals.min(),
            }

        text_lines = [
            r"$L^{CLIP+VF+S}(\theta)=\mathbb{E}_t[L^{CLIP}_t(\theta)-c_1L^{VF}_t(\theta)+c_2S[\pi_\theta](s_t)]$",
            r"$L^{CLIP}_t=\min(r_t\hat A_t,\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)$",
            r"$\hat A_t = \delta_t + (\gamma \lambda)\hat A_{t+1}$,  $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$",
            r"$V_{target}(s_t)=\hat A_t + V(s_t)$",
            "",
            f"Hyperparameters:  $\\epsilon={self.clip_range:.2f}$,  $\\gamma={self.gamma:.2f}$,  $\\lambda={self.gae_lambda:.2f}$",
            f"$c_1=0.5$,  $c_2={self.data.get('ent_coef',0.0):.2f}$",
            "",
        ]

        if metrics:
            text_lines += [
                f"Clipped steps: {metrics['clip_count']} / {metrics['n_ratios']}",
                f"$\\mathbb{{E}}[r_t\\hat A_t]={metrics['mean_unclipped']:+.3f}$",
                f"$\\mathbb{{E}}[L^{{CLIP}}]={metrics['mean_clipped']:+.3f}$",
                f"Mean ratio $r_t={metrics['ratio_mean']:.3f}$",  # summary stats
                f"Min ratio={metrics['ratio_min']:.3f}, Max ratio={metrics['ratio_max']:.3f}",
            ]

        # Numeric substitutions for key terms
        if metrics:
            substitution_lines = [
                "",
                "Numeric summary:",
                rf"$r_t \hat A_t \approx {metrics['mean_unclipped']:+.3f}$",
                rf"$\mathrm{{clip}}(r_t,1-\epsilon,1+\epsilon)\hat A_t \approx {metrics['mean_clipped']:+.3f}$",
                f"{r'$r_t$'} stats: mean={metrics['ratio_mean']:.3f}, min={metrics['ratio_min']:.3f}, max={metrics['ratio_max']:.3f}",
            ]
            text_lines.extend(substitution_lines)

        ax.text(0.02, 0.95, "\n".join(text_lines), fontsize=15, va="top", linespacing=1.4)


def load_iteration(log_path):
    with open(log_path, "r") as f:
        return json.load(f)


def list_iteration_files(log_dir):
    files = []
    for name in os.listdir(log_dir):
        if name.startswith("iteration_") and name.endswith(".json"):
            try:
                iteration = int(name.split("_")[1].split(".")[0])
            except Exception:
                continue
            files.append((iteration, os.path.join(log_dir, name)))
    files.sort(key=lambda tup: tup[0])
    return files


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Detailed PPO iteration visualization")
    parser.add_argument("--log-dir", type=str, default="logs/quick_demo", help="Directory with iteration_*.json files")
    parser.add_argument("--iteration", type=int, default=None, help="Iteration number to visualize (all if omitted)")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional override for output directory")
    args = parser.parse_args()

    iteration_files = list_iteration_files(args.log_dir)
    if not iteration_files:
        raise FileNotFoundError(f"No iteration_*.json files found in {args.log_dir}")

    output_dir = args.output_dir or os.path.join(args.log_dir, "visualizations_detailed")

    if args.iteration is not None:
        match = next((path for (it, path) in iteration_files if it == args.iteration), None)
        if match is None:
            raise FileNotFoundError(f"iteration_{args.iteration}.json not found in {args.log_dir}")
        iteration_data = load_iteration(match)
        viz = DetailedIterationVisualizer(iteration_data, output_dir=output_dir)
        viz.create_visualization()
    else:
        for iteration, path in iteration_files:
            iteration_data = load_iteration(path)
            viz = DetailedIterationVisualizer(iteration_data, output_dir=output_dir)
            viz.create_visualization()


if __name__ == "__main__":
    main()
