"""
Expert Choice Router — Each expert selects its top-K tokens.

Flips the routing direction: instead of tokens choosing experts,
each expert looks at all tokens and picks its favorites.

Load is perfectly balanced by construction (each expert picks exactly K tokens).
Tradeoff: some tokens may be dropped if no expert selects them.

Based on Zhou et al. (2022), "Mixture-of-Experts with Expert Choice Routing."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class ExpertChoiceRouter(nn.Module):
    """
    Expert Choice Router with capacity factor.

    Capacity per expert:
        K = int((num_tokens / num_experts) * capacity_factor)

    If capacity_factor = 1.0: perfectly balanced, each expert gets exactly
    its fair share. In practice, use 1.25 (25% buffer) to reduce drops.

    Dropped tokens (not selected by any expert) pass through via residual
    connection (identity) instead of being zeroed out.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_experts: int = 8,
        capacity_factor: float = 1.25,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor

        # The router gate: same architecture as token choice
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            dict with:
                'assignments': (num_experts, capacity) — token indices per expert
                'weights': (num_experts, capacity) — routing weights
                'token_was_selected': (N,) — boolean mask
                'aux_loss': tensor(0) — no aux loss needed (balance is structural)
                'info': routing metadata
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)  # (N, D)
        N = x_flat.shape[0]

        # Capacity per expert
        capacity = int((N / self.num_experts) * self.capacity_factor)
        capacity = max(capacity, 1)  # at least 1 token per expert

        # Router scores: (N, num_experts)
        logits = self.gate(x_flat)
        # Transpose to (num_experts, N) — each expert sees all token scores
        scores = F.softmax(logits, dim=0)  # softmax over tokens for each expert
        expert_scores = scores.t()  # (num_experts, N)

        # Each expert picks its top-K tokens
        top_k_weights, top_k_indices = torch.topk(
            expert_scores, k=capacity, dim=1
        )  # both: (num_experts, capacity)

        # Track which tokens were selected by at least one expert
        token_was_selected = torch.zeros(N, dtype=torch.bool, device=x.device)
        for e in range(self.num_experts):
            token_was_selected[top_k_indices[e]] = True

        # --- Compute metadata ---
        num_dropped = (~token_was_selected).sum().item()
        drop_rate = num_dropped / N

        # Expert utilization (how many unique tokens each expert got)
        # With expert choice, load is balanced by construction
        expert_counts = torch.full(
            (self.num_experts,), capacity, dtype=torch.float, device=x.device
        )
        utilization = expert_counts / (expert_counts.sum() + 1e-9)
        entropy = -(utilization * (utilization + 1e-9).log()).sum()

        logit_magnitude = logits.abs().max(dim=-1).values.mean()

        return {
            "assignments": top_k_indices,  # (E, C)
            "weights": top_k_weights,  # (E, C)
            "token_was_selected": token_was_selected,  # (N,)
            "aux_loss": torch.tensor(0.0, device=x.device),
            "info": {
                "expert_counts": expert_counts.detach(),
                "utilization_entropy": entropy.detach(),
                "logit_magnitude": logit_magnitude.detach(),
                "token_drop_rate": drop_rate,
                "num_dropped_tokens": num_dropped,
                "capacity": capacity,
                "router_probs": scores.detach(),
            },
        }
