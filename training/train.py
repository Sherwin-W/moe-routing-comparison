"""
Main Training Loop — fully instrumented, reused for every experiment.

Supports both dense baseline and MoE models. Logs all metrics from the
project plan table every N steps. Handles checkpointing and evaluation.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.transformer import build_dense_baseline
from models.moe_transformer import build_moe_model
from training.data import load_and_tokenize_wikitext103
from training.metrics import MetricsLogger, evaluate_model


def get_grad_norm(model: nn.Module) -> float:
    """Compute total gradient L2 norm."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def train(
    model_type: str = "dense",
    routing_strategy: str = "token_choice",
    num_experts: int = 8,
    num_epochs: int = 5,
    batch_size: int = 32,
    seq_len: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    log_every: int = 50,
    eval_every: int = 500,
    save_checkpoints: bool = True,
    checkpoint_dir: str = "checkpoints",
    use_wandb: bool = False,
    device: str = None,
    # Router-specific
    top_k: int = 2,
    capacity_factor: float = 1.25,
    aux_loss_weight: float = 0.01,
    zloss_weight: float = 0.001,
):
    """
    Full training pipeline for dense or MoE transformer.

    Args:
        model_type: 'dense' or 'moe'
        routing_strategy: 'token_choice', 'expert_choice', or 'zloss'
        num_experts: number of experts (only for MoE)
        ... see argparse below for all options
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Experiment naming
    if model_type == "dense":
        exp_name = "dense_baseline"
    else:
        exp_name = f"moe_{routing_strategy}_e{num_experts}"

    print(f"=" * 60)
    print(f"Experiment: {exp_name}")
    print(f"Device: {device}")
    print(f"=" * 60)

    # --- Data ---
    print("\n[1/4] Loading data...")
    train_loader, val_loader, test_loader = load_and_tokenize_wikitext103(
        seq_len=seq_len, batch_size=batch_size
    )

    # --- Model ---
    print("\n[2/4] Building model...")
    if model_type == "dense":
        model = build_dense_baseline(max_seq_len=seq_len)
    else:
        model = build_moe_model(
            routing_strategy=routing_strategy,
            num_experts=num_experts,
            max_seq_len=seq_len,
            top_k=top_k,
            capacity_factor=capacity_factor,
            aux_loss_weight=aux_loss_weight,
            zloss_weight=zloss_weight,
        )

    model = model.to(device)
    n_params = model.count_parameters()
    print(f"  Parameters: {n_params:,}")
    print(f"  Model type: {model_type}")
    if model_type == "moe":
        print(f"  Routing: {routing_strategy}")
        print(f"  Experts: {num_experts}")

    # --- Optimizer + Scheduler ---
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * num_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    # --- Logger ---
    logger = MetricsLogger(
        log_dir="results",
        experiment_name=exp_name,
        log_every_n_steps=log_every,
        use_wandb=use_wandb,
    )

    # --- Checkpoint dir ---
    ckpt_dir = Path(checkpoint_dir) / exp_name
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- Training ---
    print(f"\n[3/4] Training for {num_epochs} epochs ({total_steps} steps)...")
    global_step = 0
    best_val_ppl = float("inf")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            targets = batch["targets"].to(device)

            logger.step_start(input_ids.shape[0], input_ids.shape[1])

            # Forward
            output = model(input_ids)

            if isinstance(output, dict):
                logits = output["logits"]
                aux_loss = output.get("total_aux_loss", torch.tensor(0.0))
            else:
                logits = output
                aux_loss = torch.tensor(0.0)

            # Language modeling loss
            B, T, V = logits.shape
            lm_loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
            total_loss = lm_loss + aux_loss

            # Backward
            optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            scheduler.step()

            # --- Logging ---
            routing_summary = None
            if isinstance(output, dict) and "layer_router_info" in output:
                routing_summary = model.get_routing_summary(output["layer_router_info"])

            logger.log_step(
                step=global_step,
                train_loss=lm_loss.item(),
                grad_norm=grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm,
                aux_loss=aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss,
                routing_summary=routing_summary,
                lr=scheduler.get_last_lr()[0],
            )

            epoch_loss += lm_loss.item()
            epoch_steps += 1
            global_step += 1

            # --- Evaluation ---
            if global_step % eval_every == 0:
                eval_results = evaluate_model(model, val_loader, device)
                logger.log_eval(global_step, eval_results["val_loss"], eval_results["val_perplexity"])

                if eval_results["val_perplexity"] < best_val_ppl:
                    best_val_ppl = eval_results["val_perplexity"]
                    if save_checkpoints:
                        torch.save(
                            {
                                "step": global_step,
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "val_perplexity": best_val_ppl,
                                "config": {
                                    "model_type": model_type,
                                    "routing_strategy": routing_strategy,
                                    "num_experts": num_experts,
                                },
                            },
                            ckpt_dir / "best_model.pt",
                        )
                        print(f"  Saved best model (val_ppl={best_val_ppl:.2f})")

                model.train()

        avg_epoch_loss = epoch_loss / epoch_steps
        print(f"\nEpoch {epoch + 1}/{num_epochs} | avg_loss={avg_epoch_loss:.4f}")

        # Save epoch checkpoint
        if save_checkpoints:
            torch.save(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "val_perplexity": best_val_ppl,
                },
                ckpt_dir / f"checkpoint_epoch{epoch + 1}.pt",
            )

    # --- Final evaluation on test set ---
    print("\n[4/4] Final test evaluation...")
    test_results = evaluate_model(model, test_loader, device)
    print(f"  Test loss: {test_results['val_loss']:.4f}")
    print(f"  Test perplexity: {test_results['val_perplexity']:.2f}")

    # Save final metrics
    logger.save()

    return {
        "experiment": exp_name,
        "parameters": n_params,
        "best_val_perplexity": best_val_ppl,
        "test_perplexity": test_results["val_perplexity"],
        "test_loss": test_results["val_loss"],
    }


def main():
    parser = argparse.ArgumentParser(description="Train dense or MoE transformer on WikiText-103")

    # Model
    parser.add_argument("--model_type", type=str, default="dense", choices=["dense", "moe"])
    parser.add_argument("--routing_strategy", type=str, default="token_choice",
                        choices=["token_choice", "expert_choice", "zloss"])
    parser.add_argument("--num_experts", type=int, default=8)

    # Training
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # Logging
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--use_wandb", action="store_true")

    # Checkpoints
    parser.add_argument("--save_checkpoints", action="store_true", default=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")

    # Router-specific
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--capacity_factor", type=float, default=1.25)
    parser.add_argument("--aux_loss_weight", type=float, default=0.01)
    parser.add_argument("--zloss_weight", type=float, default=0.001)

    args = parser.parse_args()
    results = train(**vars(args))
    print(f"\n{'=' * 60}")
    print(f"FINAL RESULTS: {results}")


if __name__ == "__main__":
    main()
