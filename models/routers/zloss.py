"""
Auxiliary-Free Router with Z-Loss — removes auxiliary balancing loss entirely.

Same top-k dispatch structure as Token Choice, but:
  - No auxiliary load-balancing loss
  - Adds z-loss: penalizes large router logits for numerical stability
  - z_loss = mean(log(sum(exp(router_logits)))^2)

This eliminates the notoriously hard-to-tune auxiliary loss weight
hyperparameter while keeping training stable.

Based on ST-MoE (Zoph et al., 2022).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class AuxFreeZLossRouter(nn.Module):
    """
    Auxiliary-Free Router with z-loss regularization.

    Z-loss penalizes the router when its logits become very large,
    preventing numerical instability without explicitly enforcing
    load balance.

    z_loss = zloss_weight * mean(log(sum(exp(logits), dim=-1))^2)

    This is the LogSumExp of router logits, squared and averaged.
    When logits are small, z_loss is small. When any logit explodes,
    z_loss grows quadratically, pushing them back down.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_experts: int = 8,
        top_k: int = 2,
        zloss_weight: float = 0.001,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.zloss_weight = zloss_weight

        # Same gate architecture
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            dict with:
                'top_k_indices': (B*T, top_k)
                'top_k_weights': (B*T, top_k)
                'aux_loss': z-loss scalar (replaces aux load-balancing loss)
                'info': routing metadata
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)  # (N, D)
        N = x_flat.shape[0]

        # Router logits
        logits = self.gate(x_flat)  # (N, num_experts)
        probs = F.softmax(logits, dim=-1)  # (N, num_experts)

        # Top-k selection (same as token choice)
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # --- Z-Loss ---
        # z_loss = mean(log(sum(exp(logits), dim=-1))^2)
        # = mean(logsumexp(logits, dim=-1)^2)
        log_sum_exp = torch.logsumexp(logits, dim=-1)  # (N,)
        z_loss = self.zloss_weight * (log_sum_exp ** 2).mean()

        # --- Compute routing metadata ---
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            expert_counts.scatter_add_(
                0, top_k_indices[:, k], torch.ones(N, device=x.device)
            )

        utilization = expert_counts / (expert_counts.sum() + 1e-9)
        entropy = -(utilization * (utilization + 1e-9).log()).sum()
        logit_magnitude = logits.abs().max(dim=-1).values.mean()

        return {
            "top_k_indices": top_k_indices,
            "top_k_weights": top_k_weights,
            "aux_loss": z_loss,
            "info": {
                "expert_counts": expert_counts.detach(),
                "utilization_entropy": entropy.detach(),
                "logit_magnitude": logit_magnitude.detach(),
                "z_loss_raw": (log_sum_exp ** 2).mean().detach(),
                "router_probs": probs.detach(),
            },
        }
