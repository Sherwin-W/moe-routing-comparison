"""
Metrics Module — Perplexity, entropy, stability, and routing logging.

Reused by every experiment. Logs to JSON files and optionally to wandb.
Provides helpers for computing all metrics from the project plan table.
"""

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


class MetricsLogger:
    """
    Central logging infrastructure for all experiments.

    Logs every N steps: train loss, val perplexity, gradient norm,
    tokens/second, GPU memory, routing metrics.
    """

    def __init__(
        self,
        log_dir: str = "results",
        experiment_name: str = "experiment",
        log_every_n_steps: int = 50,
        use_wandb: bool = False,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.log_every_n_steps = log_every_n_steps
        self.use_wandb = use_wandb

        self.history: List[dict] = []
        self.step = 0
        self._step_start_time = None
        self._step_tokens = 0

        if use_wandb:
            try:
                import wandb
                wandb.init(project="moe-routing-comparison", name=experiment_name)
            except ImportError:
                print("wandb not installed, falling back to local logging")
                self.use_wandb = False

    def step_start(self, batch_size: int, seq_len: int):
        """Call at the beginning of each training step."""
        self._step_start_time = time.time()
        self._step_tokens = batch_size * seq_len

    def log_step(
        self,
        step: int,
        train_loss: float,
        grad_norm: float,
        aux_loss: float = 0.0,
        routing_summary: Optional[dict] = None,
        lr: float = 0.0,
    ):
        """Log a single training step."""
        self.step = step
        elapsed = time.time() - self._step_start_time if self._step_start_time else 0
        tokens_per_sec = self._step_tokens / elapsed if elapsed > 0 else 0

        # GPU memory
        gpu_mem_mb = 0
        if torch.cuda.is_available():
            gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        record = {
            "step": step,
            "train_loss": train_loss,
            "train_perplexity": math.exp(min(train_loss, 20)),  # cap to avoid overflow
            "aux_loss": aux_loss,
            "grad_norm": grad_norm,
            "tokens_per_sec": tokens_per_sec,
            "gpu_memory_mb": gpu_mem_mb,
            "learning_rate": lr,
        }

        if routing_summary:
            record.update(routing_summary)

        self.history.append(record)

        if step % self.log_every_n_steps == 0:
            self._print_step(record)

        if self.use_wandb:
            try:
                import wandb
                wandb.log(record, step=step)
            except Exception:
                pass

    def log_eval(self, step: int, val_loss: float, val_perplexity: float):
        """Log validation metrics."""
        record = {
            "step": step,
            "val_loss": val_loss,
            "val_perplexity": val_perplexity,
        }
        self.history.append(record)
        print(f"  [EVAL] step={step} | val_loss={val_loss:.4f} | val_ppl={val_perplexity:.2f}")

        if self.use_wandb:
            try:
                import wandb
                wandb.log(record, step=step)
            except Exception:
                pass

    def _print_step(self, record: dict):
        parts = [
            f"step={record['step']}",
            f"loss={record['train_loss']:.4f}",
            f"ppl={record['train_perplexity']:.2f}",
            f"gnorm={record['grad_norm']:.3f}",
            f"tok/s={record['tokens_per_sec']:.0f}",
            f"mem={record['gpu_memory_mb']:.0f}MB",
        ]
        if record.get("aux_loss", 0) > 0:
            parts.append(f"aux={record['aux_loss']:.4f}")
        if "avg_utilization_entropy" in record:
            parts.append(f"ent={record['avg_utilization_entropy']:.3f}")
        if "avg_token_drop_rate" in record:
            parts.append(f"drop={record['avg_token_drop_rate']:.3f}")
        print(" | ".join(parts))

    def save(self):
        """Save full history to JSON."""
        path = self.log_dir / f"{self.experiment_name}_metrics.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"Metrics saved to {path}")

    def get_final_metrics(self) -> dict:
        """Return the last validation metrics."""
        val_records = [r for r in self.history if "val_perplexity" in r]
        if val_records:
            return val_records[-1]
        return {}


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss."""
    return math.exp(min(loss, 20))


def compute_expert_utilization_entropy(expert_counts: torch.Tensor) -> float:
    """
    Compute Shannon entropy of expert utilization distribution.

    Higher entropy = more even distribution across experts.
    Max entropy = log(num_experts) when perfectly balanced.
    """
    total = expert_counts.sum()
    if total == 0:
        return 0.0
    probs = expert_counts / total
    probs = probs[probs > 0]  # avoid log(0)
    entropy = -(probs * probs.log()).sum()
    return entropy.item()


def compute_routing_stability(
    assignments_t1: Dict[int, int],
    assignments_t2: Dict[int, int],
) -> float:
    """
    Compute routing jitter: fraction of tokens that changed primary expert.

    Args:
        assignments_t1: {token_id: expert_id} at checkpoint 1
        assignments_t2: {token_id: expert_id} at checkpoint 2

    Returns:
        jitter: fraction in [0, 1] of tokens that switched experts
    """
    common_tokens = set(assignments_t1.keys()) & set(assignments_t2.keys())
    if not common_tokens:
        return 1.0
    changed = sum(
        1 for t in common_tokens if assignments_t1[t] != assignments_t2[t]
    )
    return changed / len(common_tokens)


@torch.no_grad()
def evaluate_model(model, dataloader, device: str = "cuda") -> dict:
    """
    Run evaluation and compute validation loss + perplexity.

    Works for both dense and MoE models.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_aux_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)

        output = model(input_ids)
        logits = output["logits"] if isinstance(output, dict) else output

        if isinstance(output, dict):
            logits = output["logits"]
            if "total_aux_loss" in output:
                total_aux_loss += output["total_aux_loss"].item()
        else:
            logits = output

        # Cross-entropy loss
        B, T, V = logits.shape
        loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
        total_loss += loss.item() * (B * T)
        total_tokens += B * T

    avg_loss = total_loss / total_tokens
    return {
        "val_loss": avg_loss,
        "val_perplexity": compute_perplexity(avg_loss),
        "val_aux_loss": total_aux_loss / max(len(dataloader), 1),
    }
