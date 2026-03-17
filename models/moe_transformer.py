"""
MoE Transformer — Full language model with MoE FFN layers.

Identical to the dense baseline except transformer blocks use MoELayer
instead of a standard FFN. Attention, embedding, and output head are shared.
"""

import math
import torch
import torch.nn as nn
from typing import Dict, List

from models.transformer import PositionalEncoding
from models.moe_layer import MoETransformerBlock


class MoETransformer(nn.Module):
    """
    Transformer LM with Mixture-of-Experts FFN layers.

    All MoE layers use the same routing strategy. The total FFN parameter
    count matches the dense baseline when d_expert = d_ff / num_experts.
    """

    def __init__(
        self,
        vocab_size: int = 50257,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1024,
        num_experts: int = 8,
        routing_strategy: str = "token_choice",
        max_seq_len: int = 256,
        dropout: float = 0.1,
        tie_weights: bool = True,
        # Router kwargs
        top_k: int = 2,
        capacity_factor: float = 1.25,
        aux_loss_weight: float = 0.01,
        zloss_weight: float = 0.001,
    ):
        super().__init__()
        self.d_model = d_model
        self.routing_strategy = routing_strategy
        self.num_experts = num_experts

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_seq_len, dropout)

        router_kwargs = dict(
            top_k=top_k,
            capacity_factor=capacity_factor,
            aux_loss_weight=aux_loss_weight,
            zloss_weight=zloss_weight,
        )

        self.layers = nn.ModuleList(
            [
                MoETransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    num_experts=num_experts,
                    routing_strategy=routing_strategy,
                    dropout=dropout,
                    **router_kwargs,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.output_proj.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float("-inf"))

    def forward(self, input_ids: torch.Tensor) -> Dict:
        """
        Args:
            input_ids: (batch, seq_len)

        Returns:
            dict with:
                'logits': (batch, seq_len, vocab_size)
                'total_aux_loss': scalar — sum of aux losses from all MoE layers
                'layer_router_info': list of per-layer routing metadata
        """
        B, T = input_ids.shape
        x = self.token_embed(input_ids) * math.sqrt(self.d_model)
        x = self.pos_enc(x)

        causal_mask = self._generate_causal_mask(T, x.device)

        total_aux_loss = torch.tensor(0.0, device=x.device)
        layer_router_info: List[dict] = []

        for layer in self.layers:
            result = layer(x, attn_mask=causal_mask)
            x = result["hidden_states"]
            total_aux_loss = total_aux_loss + result["aux_loss"]
            layer_router_info.append(result["router_info"])

        x = self.final_norm(x)
        logits = self.output_proj(x)

        return {
            "logits": logits,
            "total_aux_loss": total_aux_loss,
            "layer_router_info": layer_router_info,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_routing_summary(self, layer_router_info: List[dict]) -> dict:
        """Aggregate routing metadata across layers for logging."""
        avg_entropy = torch.stack(
            [info["utilization_entropy"] for info in layer_router_info if "utilization_entropy" in info]
        ).mean()

        avg_logit_mag = torch.stack(
            [info["logit_magnitude"] for info in layer_router_info if "logit_magnitude" in info]
        ).mean()

        summary = {
            "avg_utilization_entropy": avg_entropy.item(),
            "avg_logit_magnitude": avg_logit_mag.item(),
        }

        # Token drop rate (only for expert choice)
        if "token_drop_rate" in layer_router_info[0]:
            avg_drop = sum(
                info["token_drop_rate"] for info in layer_router_info
            ) / len(layer_router_info)
            summary["avg_token_drop_rate"] = avg_drop

        # Z-loss (only for zloss router)
        if "z_loss_raw" in layer_router_info[0]:
            avg_zloss = torch.stack(
                [info["z_loss_raw"] for info in layer_router_info]
            ).mean()
            summary["avg_z_loss_raw"] = avg_zloss.item()

        return summary


def build_moe_model(routing_strategy: str = "token_choice", num_experts: int = 8, **kwargs) -> MoETransformer:
    """Factory function with project defaults."""
    defaults = dict(
        vocab_size=50257,
        d_model=256,
        n_layers=6,
        n_heads=8,
        d_ff=1024,
        num_experts=num_experts,
        routing_strategy=routing_strategy,
        max_seq_len=256,
        dropout=0.1,
    )
    defaults.update(kwargs)
    return MoETransformer(**defaults)
