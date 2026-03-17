"""
MoE FFN Layer — shared scaffold for all routing strategies.

Replaces the standard FFN in a transformer block with multiple expert FFNs
plus a router that decides which expert(s) process each token.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from models.routers.token_choice import TokenChoiceRouter
from models.routers.expert_choice import ExpertChoiceRouter
from models.routers.zloss import AuxFreeZLossRouter


class ExpertFFN(nn.Module):
    """Single expert: two-layer FFN with ReLU, identical structure to dense FFN."""

    def __init__(self, d_model: int, d_expert: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_expert)
        self.linear2 = nn.Linear(d_expert, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class MoELayer(nn.Module):
    """
    Mixture of Experts FFN layer.

    Supports three routing strategies via `routing_strategy`:
      - 'token_choice': top-2 token choice with aux load-balancing loss
      - 'expert_choice': expert picks tokens, with capacity factor
      - 'zloss': token choice without aux loss, with z-loss regularization

    Parameter count is held constant vs. the dense baseline by setting:
      d_expert = d_ff / num_experts
    """

    ROUTER_CLASSES = {
        "token_choice": TokenChoiceRouter,
        "expert_choice": ExpertChoiceRouter,
        "zloss": AuxFreeZLossRouter,
    }

    def __init__(
        self,
        d_model: int = 256,
        d_ff: int = 1024,
        num_experts: int = 8,
        routing_strategy: str = "token_choice",
        dropout: float = 0.1,
        # Router-specific kwargs
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_weight: float = 0.01,
        zloss_weight: float = 0.001,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.routing_strategy = routing_strategy

        # Each expert has d_ff/num_experts hidden dim to match dense param count
        d_expert = d_ff // num_experts
        self.d_expert = d_expert

        # Build experts
        self.experts = nn.ModuleList(
            [ExpertFFN(d_model, d_expert, dropout) for _ in range(num_experts)]
        )

        # Build router
        router_cls = self.ROUTER_CLASSES[routing_strategy]
        router_kwargs = dict(d_model=d_model, num_experts=num_experts)

        if routing_strategy == "token_choice":
            router_kwargs.update(top_k=top_k, aux_loss_weight=aux_loss_weight)
        elif routing_strategy == "expert_choice":
            router_kwargs.update(capacity_factor=capacity_factor)
        elif routing_strategy == "zloss":
            router_kwargs.update(top_k=top_k, zloss_weight=zloss_weight)

        self.router = router_cls(**router_kwargs)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            dict with:
                'output': (batch, seq_len, d_model) — the MoE FFN output
                'aux_loss': scalar auxiliary/z-loss for this layer
                'router_info': dict of routing metadata for logging
        """
        B, T, D = x.shape

        # Router decides assignments
        routing_result = self.router(x)  # strategy-specific dict

        if self.routing_strategy == "token_choice":
            output = self._dispatch_token_choice(x, routing_result)
        elif self.routing_strategy == "expert_choice":
            output = self._dispatch_expert_choice(x, routing_result)
        elif self.routing_strategy == "zloss":
            output = self._dispatch_token_choice(x, routing_result)  # same dispatch
        else:
            raise ValueError(f"Unknown routing strategy: {self.routing_strategy}")

        return {
            "output": output,
            "aux_loss": routing_result.get("aux_loss", torch.tensor(0.0, device=x.device)),
            "router_info": routing_result.get("info", {}),
        }

    def _dispatch_token_choice(
        self, x: torch.Tensor, routing_result: dict
    ) -> torch.Tensor:
        """
        Token Choice dispatch: each token is sent to its top-k experts.
        Used by both 'token_choice' and 'zloss' strategies.

        routing_result contains:
            'top_k_indices': (B*T, top_k) — which experts each token chose
            'top_k_weights': (B*T, top_k) — softmax weights for combination
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)  # (N, D) where N = B*T

        top_k_indices = routing_result["top_k_indices"]  # (N, top_k)
        top_k_weights = routing_result["top_k_weights"]  # (N, top_k)
        top_k = top_k_indices.shape[1]

        # Initialize output
        output = torch.zeros_like(x_flat)

        # Process each expert
        for expert_idx in range(self.num_experts):
            # Find which (token, slot) pairs selected this expert
            mask = top_k_indices == expert_idx  # (N, top_k)
            token_mask = mask.any(dim=1)  # (N,) — tokens that use this expert

            if not token_mask.any():
                continue

            # Get tokens for this expert
            expert_input = x_flat[token_mask]  # (n_tokens, D)
            expert_output = self.experts[expert_idx](expert_input)  # (n_tokens, D)

            # Weighted sum of expert outputs for each selected token
            # Sum weights across slots where this expert was selected
            weights = (mask.float() * top_k_weights).sum(dim=1)  # (N,)
            selected_weights = weights[token_mask].unsqueeze(1)  # (n_tokens, 1)

            output[token_mask] += expert_output * selected_weights

        return output.reshape(B, T, D)

    def _dispatch_expert_choice(
        self, x: torch.Tensor, routing_result: dict
    ) -> torch.Tensor:
        """
        Expert Choice dispatch: each expert picks its top-K tokens.

        routing_result contains:
            'assignments': (num_experts, capacity) — token indices each expert picked
            'weights': (num_experts, capacity) — routing weights
            'token_was_selected': (B*T,) — boolean mask of selected tokens
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)

        assignments = routing_result["assignments"]  # (E, C)
        weights = routing_result["weights"]  # (E, C)
        token_selected = routing_result["token_was_selected"]  # (N,)

        # Initialize output as a copy of input (residual for dropped tokens)
        output = x_flat.clone()

        # Zero out selected tokens — they'll be replaced by expert outputs
        output[token_selected] = 0.0

        for expert_idx in range(self.num_experts):
            token_indices = assignments[expert_idx]  # (C,)
            expert_weights = weights[expert_idx]  # (C,)

            # Gather tokens assigned to this expert
            expert_input = x_flat[token_indices]  # (C, D)
            expert_output = self.experts[expert_idx](expert_input)  # (C, D)

            # Scatter weighted outputs back
            weighted_output = expert_output * expert_weights.unsqueeze(1)

            # Accumulate (a token can be picked by multiple experts)
            output.index_add_(0, token_indices, weighted_output)

        return output.reshape(B, T, D)


class MoETransformerBlock(nn.Module):
    """Transformer block with MoE FFN instead of dense FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_experts: int,
        routing_strategy: str,
        dropout: float = 0.1,
        **router_kwargs,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.moe = MoELayer(
            d_model=d_model,
            d_ff=d_ff,
            num_experts=num_experts,
            routing_strategy=routing_strategy,
            dropout=dropout,
            **router_kwargs,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor = None
    ) -> Dict[str, torch.Tensor]:
        # Attention (same as dense)
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=attn_mask)
        x = x + self.dropout1(attn_out)

        # MoE FFN
        normed = self.norm2(x)
        moe_result = self.moe(normed)
        x = x + moe_result["output"]

        return {
            "hidden_states": x,
            "aux_loss": moe_result["aux_loss"],
            "router_info": moe_result["router_info"],
        }
