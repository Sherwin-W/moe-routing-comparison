"""
Token Choice Router (Top-2) — Baseline routing strategy.

Each token computes scores over all experts and picks its top-2.
Auxiliary load-balancing loss penalizes uneven token distribution
across experts (prevents expert collapse).

This is how Mixtral (Jiang et al., 2024) works.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class TokenChoiceRouter(nn.Module):
    """
    Token Choice (Top-K) Router with auxiliary load-balancing loss.

    Router is a single linear layer:
        input: token embedding (d_model)
        output: score per expert (num_experts)

    The auxiliary loss is:
        L_aux = aux_loss_weight * num_experts * sum(f_i * P_i)
    where:
        f_i = fraction of tokens dispatched to expert i
        P_i = mean routing probability for expert i
    Minimized when both f and P are uniform (1/num_experts).
    """

    def __init__(
        self,
        d_model: int = 256,
        num_experts: int = 8,
        top_k: int = 2,
        aux_loss_weight: float = 0.01,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_weight = aux_loss_weight

        # The router: one linear layer
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model) — token representations

        Returns:
            dict with:
                'top_k_indices': (B*T, top_k) — chosen expert indices per token
                'top_k_weights': (B*T, top_k) — normalized weights per token
                'aux_loss': scalar load-balancing loss
                'info': dict with routing metadata for logging
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)  # (N, D)
        N = x_flat.shape[0]

        # Router logits and probabilities
        logits = self.gate(x_flat)  # (N, num_experts)
        probs = F.softmax(logits, dim=-1)  # (N, num_experts)

        # Top-k selection
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        # Renormalize weights so they sum to 1 per token
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # --- Auxiliary load-balancing loss ---
        # f_i: fraction of tokens dispatched to expert i
        # We use a differentiable approximation: mean of top-k one-hot indicators
        # For actual fraction, we count how many tokens selected each expert
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            expert_counts.scatter_add_(
                0, top_k_indices[:, k], torch.ones(N, device=x.device)
            )
        f = expert_counts / (N * self.top_k)  # fraction of assignments per expert

        # P_i: mean routing probability for expert i (differentiable)
        P = probs.mean(dim=0)  # (num_experts,)

        # Aux loss: encourages f and P to both be uniform
        aux_loss = self.aux_loss_weight * self.num_experts * (f * P).sum()

        # --- Compute routing metadata ---
        # Expert utilization entropy
        utilization = expert_counts / (expert_counts.sum() + 1e-9)
        entropy = -(utilization * (utilization + 1e-9).log()).sum()

        # Router confidence: mean of max logit magnitude
        logit_magnitude = logits.abs().max(dim=-1).values.mean()

        return {
            "top_k_indices": top_k_indices,
            "top_k_weights": top_k_weights,
            "aux_loss": aux_loss,
            "info": {
                "expert_counts": expert_counts.detach(),
                "utilization_entropy": entropy.detach(),
                "logit_magnitude": logit_magnitude.detach(),
                "router_probs": probs.detach(),
            },
        }
