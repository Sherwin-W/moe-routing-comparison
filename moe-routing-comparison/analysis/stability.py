"""
Routing Stability / Jitter Analysis — Task 13.

Compare expert assignments for the same tokens across checkpoints.
Measure what fraction of tokens change their primary expert assignment.

Also generates stability-over-time plots.
"""

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@torch.no_grad()
def get_token_expert_assignments(
    model,
    dataloader,
    device: str = "cuda",
    max_batches: int = 50,
) -> Dict[int, int]:
    """
    Run data through model, return {token_id: primary_expert_id}.

    For tokens that appear multiple times, uses the most frequent expert.
    """
    model.eval()
    token_expert_votes = defaultdict(lambda: defaultdict(int))

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        output = model(input_ids)

        if "layer_router_info" not in output:
            break

        # Use last layer's routing
        router_info = output["layer_router_info"][-1]
        if "router_probs" not in router_info:
            break

        probs = router_info["router_probs"]
        primary_experts = probs.argmax(dim=-1).cpu()
        flat_ids = input_ids.reshape(-1).cpu()

        for i, token_id in enumerate(flat_ids):
            tid = token_id.item()
            expert = primary_experts[i].item()
            token_expert_votes[tid][expert] += 1

    # For each token, pick the majority expert
    assignments = {}
    for tid, votes in token_expert_votes.items():
        assignments[tid] = max(votes, key=votes.get)

    return assignments


def compute_jitter(
    assignments_a: Dict[int, int],
    assignments_b: Dict[int, int],
) -> float:
    """
    Compute routing jitter between two checkpoints.

    Jitter = fraction of shared tokens that changed primary expert.
    0.0 = perfectly stable, 1.0 = completely different.
    """
    common = set(assignments_a.keys()) & set(assignments_b.keys())
    if not common:
        return 1.0
    changed = sum(1 for t in common if assignments_a[t] != assignments_b[t])
    return changed / len(common)


def analyze_stability_across_checkpoints(
    model_cls,
    model_kwargs: dict,
    checkpoint_paths: List[str],
    dataloader,
    device: str = "cuda",
    max_batches: int = 50,
) -> dict:
    """
    Load multiple checkpoints, compute pairwise jitter, and return results.

    Args:
        model_cls: model class (MoETransformer)
        model_kwargs: kwargs to instantiate model
        checkpoint_paths: list of checkpoint file paths in chronological order
        dataloader: test data
    """
    print("Analyzing routing stability across checkpoints...")
    all_assignments = []
    checkpoint_names = []

    for ckpt_path in checkpoint_paths:
        path = Path(ckpt_path)
        if not path.exists():
            print(f"  Skipping missing checkpoint: {ckpt_path}")
            continue

        print(f"  Loading {path.name}...")
        model = model_cls(**model_kwargs).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])

        assignments = get_token_expert_assignments(model, dataloader, device, max_batches)
        all_assignments.append(assignments)
        checkpoint_names.append(path.stem)
        del model

    if len(all_assignments) < 2:
        print("Need at least 2 checkpoints for stability analysis.")
        return {}

    # Compute pairwise jitter (consecutive checkpoints)
    jitter_values = []
    jitter_labels = []
    for i in range(len(all_assignments) - 1):
        j = compute_jitter(all_assignments[i], all_assignments[i + 1])
        jitter_values.append(j)
        jitter_labels.append(f"{checkpoint_names[i]} → {checkpoint_names[i + 1]}")
        print(f"  Jitter {jitter_labels[-1]}: {j:.4f}")

    # Also compute jitter from first to last
    first_to_last = compute_jitter(all_assignments[0], all_assignments[-1])
    print(f"  Jitter {checkpoint_names[0]} → {checkpoint_names[-1]}: {first_to_last:.4f}")

    return {
        "jitter_consecutive": list(zip(jitter_labels, jitter_values)),
        "jitter_first_to_last": first_to_last,
        "checkpoint_names": checkpoint_names,
    }


def plot_stability(
    jitter_data: dict,
    save_path: str = "results/figures/routing_stability.png",
    title: str = "Routing Stability Across Checkpoints",
):
    """Plot jitter over training progress."""
    if not jitter_data or not jitter_data.get("jitter_consecutive"):
        print("No jitter data to plot.")
        return

    labels = [item[0] for item in jitter_data["jitter_consecutive"]]
    values = [item[1] for item in jitter_data["jitter_consecutive"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(values))
    ax.bar(x, values, color="#4C72B0", edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Jitter (fraction of tokens that changed expert)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.axhline(y=jitter_data["jitter_first_to_last"], color="red",
               linestyle="--", label=f"First→Last: {jitter_data['jitter_first_to_last']:.3f}")
    ax.legend()
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Stability plot saved to {save_path}")
