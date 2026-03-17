"""
Router Heatmap Generation — Task 13.

After training, run the test set through the model and record which expert
each token gets routed to. Group tokens by category and produce heatmaps.

Token categories:
  - Punctuation (. , ! ? ;)
  - Numbers and dates
  - Common function words (the, a, is, of)
  - Proper nouns (capitalized tokens)
  - Content words (everything else)

Output: heatmap where rows = token categories, columns = experts,
color = routing frequency.
"""

import os
import sys
import json
from collections import defaultdict
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Common English function words
FUNCTION_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over",
    "under", "again", "further", "then", "once", "and", "but", "or", "nor",
    "not", "so", "yet", "both", "either", "neither", "each", "every", "all",
    "any", "few", "more", "most", "other", "some", "such", "no", "only",
    "own", "same", "than", "too", "very", "just", "because", "if", "when",
    "while", "that", "which", "who", "whom", "this", "these", "those",
    "it", "its", "he", "she", "they", "them", "his", "her", "their",
    "my", "your", "our", "i", "me", "we", "you",
}


def categorize_token(token_str: str) -> str:
    """Classify a decoded token string into one of 5 categories."""
    stripped = token_str.strip()
    if not stripped:
        return "other"

    # Punctuation
    if all(c in ".,!?;:'\"-()[]{}@#$%^&*+=<>/\\|`~" for c in stripped):
        return "punctuation"

    # Numbers and dates
    if any(c.isdigit() for c in stripped):
        return "numbers"

    # Function words (case-insensitive)
    if stripped.lower() in FUNCTION_WORDS:
        return "function_words"

    # Proper nouns (starts with uppercase, not sentence-initial heuristic)
    # GPT-2 BPE tokens starting with Ġ + uppercase are typically proper nouns
    clean = stripped.lstrip("Ġ").lstrip()
    if clean and clean[0].isupper() and len(clean) > 1:
        return "proper_nouns"

    return "content_words"


@torch.no_grad()
def collect_routing_assignments(
    model,
    dataloader,
    tokenizer,
    device: str = "cuda",
    max_batches: int = 100,
) -> dict:
    """
    Run data through model and collect expert assignments per token.

    Returns:
        {
            'category_expert_counts': {category: [count_expert_0, ..., count_expert_E]},
            'token_assignments': {token_id: [expert_id, ...]} (for stability analysis),
        }
    """
    model.eval()
    num_experts = model.num_experts

    # Category -> expert -> count
    category_expert_counts = defaultdict(lambda: np.zeros(num_experts))
    # token_id -> list of primary expert assignments
    token_assignments = defaultdict(list)

    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        output = model(input_ids)

        if "layer_router_info" not in output:
            print("Warning: model does not expose router info")
            return {}

        # Use the last MoE layer's routing info for heatmaps
        router_info = output["layer_router_info"][-1]

        # Get token-to-expert assignments
        # For token choice / zloss: extract from router_probs
        if "router_probs" in router_info:
            probs = router_info["router_probs"]  # (N, E)
            primary_experts = probs.argmax(dim=-1).cpu()  # (N,)
        else:
            continue

        # Decode tokens and categorize
        flat_ids = input_ids.reshape(-1).cpu()
        for i, token_id in enumerate(flat_ids):
            tid = token_id.item()
            token_str = tokenizer.decode([tid])
            category = categorize_token(token_str)

            expert_idx = primary_experts[i].item()
            category_expert_counts[category][expert_idx] += 1
            token_assignments[tid].append(expert_idx)

    return {
        "category_expert_counts": dict(category_expert_counts),
        "token_assignments": dict(token_assignments),
    }


def plot_routing_heatmap(
    category_expert_counts: dict,
    num_experts: int,
    title: str = "Router Heatmap: Token Category × Expert",
    save_path: str = "results/figures/routing_heatmap.png",
):
    """
    Plot heatmap: rows = token categories, columns = experts,
    color = normalized routing frequency.
    """
    categories = ["punctuation", "numbers", "function_words", "proper_nouns", "content_words"]
    category_labels = ["Punctuation", "Numbers/Dates", "Function Words", "Proper Nouns", "Content Words"]

    # Build matrix
    matrix = np.zeros((len(categories), num_experts))
    for i, cat in enumerate(categories):
        if cat in category_expert_counts:
            counts = category_expert_counts[cat]
            total = counts.sum()
            if total > 0:
                matrix[i] = counts / total  # normalize per category

    fig, ax = plt.subplots(figsize=(max(10, num_experts * 0.8), 6))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    # Labels
    ax.set_xticks(range(num_experts))
    ax.set_xticklabels([f"E{i}" for i in range(num_experts)], fontsize=10)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(category_labels, fontsize=11)
    ax.set_xlabel("Expert", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Annotate cells with values
    for i in range(len(categories)):
        for j in range(num_experts):
            val = matrix[i, j]
            color = "white" if val > 0.3 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)

    plt.colorbar(im, ax=ax, label="Routing Frequency (normalized per category)")
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Heatmap saved to {save_path}")


def generate_heatmaps(
    model,
    dataloader,
    tokenizer,
    device: str = "cuda",
    save_dir: str = "results/figures",
    experiment_name: str = "moe",
    max_batches: int = 100,
):
    """Full pipeline: collect assignments -> plot heatmap."""
    print(f"Collecting routing assignments for {experiment_name}...")
    data = collect_routing_assignments(model, dataloader, tokenizer, device, max_batches)

    if not data:
        print("No routing data collected.")
        return

    num_experts = model.num_experts
    save_path = f"{save_dir}/routing_heatmap_{experiment_name}.png"

    plot_routing_heatmap(
        data["category_expert_counts"],
        num_experts=num_experts,
        title=f"Routing Heatmap — {experiment_name}",
        save_path=save_path,
    )

    # Save raw data as JSON
    json_path = f"{save_dir}/routing_data_{experiment_name}.json"
    serializable = {
        cat: counts.tolist() for cat, counts in data["category_expert_counts"].items()
    }
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Raw routing data saved to {json_path}")

    return data
