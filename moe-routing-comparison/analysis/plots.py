"""
Plotting utilities for all experiment results.

Generates:
  - Loss curve comparisons across routers
  - Perplexity vs. expert count (scaling ablation)
  - Utilization entropy vs. expert count
  - Convergence speed comparison
  - Results summary table
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


def load_metrics(path: str) -> List[dict]:
    """Load a metrics JSON file."""
    with open(path) as f:
        return json.load(f)


def smooth(values: list, window: int = 10) -> list:
    """Simple moving average smoothing."""
    if len(values) < window:
        return values
    smoothed = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        smoothed.append(sum(values[start : i + 1]) / (i - start + 1))
    return smoothed


def plot_loss_curves(
    metrics_dict: Dict[str, str],
    save_path: str = "results/figures/loss_curves.png",
    smooth_window: int = 20,
):
    """
    Plot training loss curves for multiple experiments.

    Args:
        metrics_dict: {experiment_name: path_to_metrics_json}
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    for idx, (name, path) in enumerate(metrics_dict.items()):
        metrics = load_metrics(path)
        train_records = [r for r in metrics if "train_loss" in r]
        val_records = [r for r in metrics if "val_perplexity" in r]

        steps = [r["step"] for r in train_records]
        losses = [r["train_loss"] for r in train_records]
        smoothed_losses = smooth(losses, smooth_window)
        color = colors[idx % len(colors)]

        axes[0].plot(steps, smoothed_losses, label=name, color=color, linewidth=1.5)

        if val_records:
            val_steps = [r["step"] for r in val_records]
            val_ppls = [r["val_perplexity"] for r in val_records]
            axes[1].plot(val_steps, val_ppls, label=name, color=color,
                         linewidth=1.5, marker="o", markersize=4)

    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Training Loss")
    axes[0].set_title("Training Loss Curves", fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Validation Perplexity")
    axes[1].set_title("Validation Perplexity", fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Loss curves saved to {save_path}")


def plot_scaling_ablation(
    results: List[dict],
    save_path: str = "results/figures/scaling_ablation.png",
):
    """
    Plot perplexity vs. expert count and entropy vs. expert count.

    Args:
        results: list of dicts with keys:
            'num_experts', 'test_perplexity', 'avg_utilization_entropy'
    """
    results = sorted(results, key=lambda r: r["num_experts"])
    n_experts = [r["num_experts"] for r in results]
    ppls = [r["test_perplexity"] for r in results]
    entropies = [r.get("avg_utilization_entropy", 0) for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Perplexity vs expert count
    axes[0].plot(n_experts, ppls, "o-", color="#4C72B0", linewidth=2, markersize=8)
    axes[0].set_xlabel("Number of Experts", fontsize=12)
    axes[0].set_ylabel("Test Perplexity", fontsize=12)
    axes[0].set_title("Perplexity vs. Expert Count", fontweight="bold")
    axes[0].set_xticks(n_experts)
    axes[0].grid(alpha=0.3)

    # Entropy vs expert count
    max_entropies = [np.log(n) for n in n_experts]  # theoretical max
    axes[1].plot(n_experts, entropies, "o-", color="#55A868",
                 linewidth=2, markersize=8, label="Actual")
    axes[1].plot(n_experts, max_entropies, "--", color="#999999",
                 linewidth=1.5, label="Max (uniform)")
    axes[1].set_xlabel("Number of Experts", fontsize=12)
    axes[1].set_ylabel("Utilization Entropy", fontsize=12)
    axes[1].set_title("Expert Utilization Entropy vs. Count", fontweight="bold")
    axes[1].set_xticks(n_experts)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Scaling ablation plot saved to {save_path}")


def plot_router_entropy_over_time(
    metrics_dict: Dict[str, str],
    save_path: str = "results/figures/entropy_over_time.png",
):
    """Plot utilization entropy across training steps for each router."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    for idx, (name, path) in enumerate(metrics_dict.items()):
        metrics = load_metrics(path)
        records = [r for r in metrics if "avg_utilization_entropy" in r]
        if not records:
            continue
        steps = [r["step"] for r in records]
        ents = [r["avg_utilization_entropy"] for r in records]
        smoothed = smooth(ents, 10)
        ax.plot(steps, smoothed, label=name, color=colors[idx % len(colors)], linewidth=1.5)

    ax.set_xlabel("Step")
    ax.set_ylabel("Utilization Entropy")
    ax.set_title("Expert Utilization Entropy Over Training", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Entropy plot saved to {save_path}")


def plot_token_drop_rate(
    metrics_path: str,
    save_path: str = "results/figures/token_drop_rate.png",
    experiment_name: str = "Expert Choice",
):
    """Plot token drop rate over training (only for Expert Choice)."""
    metrics = load_metrics(metrics_path)
    records = [r for r in metrics if "avg_token_drop_rate" in r]
    if not records:
        print("No token drop rate data found.")
        return

    steps = [r["step"] for r in records]
    drop_rates = [r["avg_token_drop_rate"] for r in records]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, smooth(drop_rates, 10), color="#DD8452", linewidth=1.5)
    ax.axhline(y=0.10, color="red", linestyle="--", alpha=0.7, label="10% threshold")
    ax.fill_between(steps, 0, smooth(drop_rates, 10), alpha=0.15, color="#DD8452")
    ax.set_xlabel("Step")
    ax.set_ylabel("Token Drop Rate")
    ax.set_title(f"Token Drop Rate — {experiment_name}", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(0, max(drop_rates) * 1.2 + 0.01)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Drop rate plot saved to {save_path}")


def generate_results_table(
    results: List[dict],
    save_path: str = "results/tables/main_results.txt",
):
    """
    Generate the main results comparison table.

    Expects list of dicts with keys:
        experiment, parameters, test_perplexity, best_val_perplexity
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    header = f"{'Experiment':<30} {'Params':>10} {'Val PPL':>10} {'Test PPL':>10}"
    separator = "-" * len(header)

    lines = [separator, header, separator]
    for r in results:
        lines.append(
            f"{r['experiment']:<30} {r['parameters']:>10,} "
            f"{r['best_val_perplexity']:>10.2f} {r['test_perplexity']:>10.2f}"
        )
    lines.append(separator)

    table = "\n".join(lines)
    with open(save_path, "w") as f:
        f.write(table)
    print(table)
    print(f"\nTable saved to {save_path}")
    return table
