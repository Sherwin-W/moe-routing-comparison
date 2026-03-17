# MoE Routing Strategy Comparison

**CS273P Final Project** — Comparing three Mixture-of-Experts routing strategies on WikiText-103 language modeling.

## Project Overview

This project compares three MoE routing strategies on a transformer language model trained on WikiText-103:

| Strategy | How it works | Key property |
|---|---|---|
| **Token Choice (top-2)** | Each token picks its top-2 experts | Requires auxiliary load-balancing loss |
| **Expert Choice** | Each expert picks its top-K tokens | Load balanced by construction; some tokens dropped |
| **Auxiliary-Free (z-loss)** | Token choice without aux loss; z-loss regularization | Eliminates hard-to-tune hyperparameter |

All three are compared against a **dense baseline** (standard transformer with no MoE) at matched parameter counts.

---

## Setup Instructions

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/moe-routing-comparison.git
cd moe-routing-comparison

# Install dependencies
pip install -r requirements.txt
```

**Hardware:** Designed for Google Colab T4 GPU. All experiments complete in ~1 hour each.

---

## How to Train From Scratch

### 1. Run sanity checks first (2 minutes)
```bash
python experiments/sanity_check.py
```
Verifies all three routers on a tiny model — loss goes down, no NaNs, non-zero entropy.

### 2. Train the dense baseline
```bash
bash experiments/run_baseline.sh
```

### 3. Train all three MoE routers
```bash
bash experiments/run_main_comparison.sh
```

### 4. Run the scaling ablation (4/8/16/32 experts)
```bash
bash experiments/run_scaling_ablation.sh token_choice  # or your best router
```

---

## How to Run the Demo Notebook

```bash
jupyter notebook notebooks/demo.ipynb
```

The notebook loads pretrained checkpoints (no retraining needed) and reproduces:
- Router assignment visualization on sample text
- Main results table
- Routing heatmaps
- Loss curves and ablation plots

**Runtime: < 15 minutes on Colab T4.**

---

## Where to Download WikiText-103

WikiText-103 is downloaded automatically via HuggingFace Datasets:
```python
from datasets import load_dataset
dataset = load_dataset("wikitext", "wikitext-103-v1")
```

No manual download needed. ~500MB, tokenized with GPT-2 BPE (50,257 vocab).

---

## Expert Choice Capacity Factor — Explained

This is the key mechanism that makes Expert Choice routing work:

```
┌─────────────────────────────────────────────────────┐
│                   TOKEN CHOICE                       │
│                                                      │
│   Token₁ ──→ scores all experts ──→ picks Expert 2,5│
│   Token₂ ──→ scores all experts ──→ picks Expert 2,2│  ← imbalanced!
│   Token₃ ──→ scores all experts ──→ picks Expert 2,7│
│   Token₄ ──→ scores all experts ──→ picks Expert 2,1│
│                                                      │
│   Problem: Expert 2 is overloaded (4/4 tokens)      │
│   Solution: auxiliary loss to penalize imbalance     │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                   EXPERT CHOICE                      │
│                                                      │
│   Expert₁ ──→ scores all tokens ──→ picks Token 1,3 │
│   Expert₂ ──→ scores all tokens ──→ picks Token 2,4 │  ← balanced!
│   Expert₃ ──→ scores all tokens ──→ picks Token 1,2 │
│   Expert₄ ──→ scores all tokens ──→ picks Token 3,4 │
│                                                      │
│   Each expert picks exactly K tokens:                │
│   K = (num_tokens / num_experts) × capacity_factor   │
│                                                      │
│   capacity_factor = 1.0  → perfect balance, more drops│
│   capacity_factor = 1.25 → 25% buffer, fewer drops   │
│                                                      │
│   Dropped tokens (not picked by any expert):         │
│   → pass through via residual (identity) connection  │
└─────────────────────────────────────────────────────┘
```

### Capacity Factor Formula

```python
capacity = int((sequence_length / num_experts) * capacity_factor)
```

With 256 tokens, 8 experts, capacity_factor=1.25:
- Each expert picks: `int(256/8 × 1.25) = 40 tokens`
- Total slots: `8 × 40 = 320` (but only 256 tokens exist)
- Buffer ensures most tokens get picked by at least one expert

**If token drop rate exceeds 10%, increase capacity_factor.**

---

## File Structure

```
moe-routing-comparison/
├── models/
│   ├── transformer.py          # Dense baseline transformer
│   ├── moe_layer.py            # MoE FFN layer (shared scaffold)
│   ├── moe_transformer.py      # Full MoE transformer model
│   └── routers/
│       ├── token_choice.py     # Top-2 token choice router
│       ├── expert_choice.py    # Expert choice with capacity factor
│       └── zloss.py            # Auxiliary-free z-loss router
├── training/
│   ├── train.py                # Main training loop
│   ├── data.py                 # WikiText-103 loading + tokenization
│   └── metrics.py              # Perplexity, entropy, stability logging
├── experiments/
│   ├── sanity_check.py         # Verify routers before full training
│   ├── run_baseline.sh         # Dense baseline
│   ├── run_main_comparison.sh  # All three routers
│   └── run_scaling_ablation.sh # 4/8/16/32 expert sweep
├── analysis/
│   ├── heatmaps.py             # Router heatmap generation
│   ├── stability.py            # Routing stability / jitter analysis
│   └── plots.py                # Loss curves, ablation plots, tables
├── notebooks/
│   └── demo.ipynb              # Professor-facing demo notebook
├── results/
│   ├── figures/
│   └── tables/
├── requirements.txt
└── README.md
```

---

## Model Specifications

| Parameter | Value |
|---|---|
| Layers | 6 |
| Attention heads | 8 |
| Embedding dim | 256 |
| Dense FFN hidden dim | 1024 |
| Expert FFN hidden dim | 1024 / num_experts |
| Sequence length | 256 |
| Tokenizer | GPT-2 BPE (50,257 vocab) |
| Parameters (dense) | ~15M |

**Key design choice:** Each expert's FFN hidden dim = `d_ff / num_experts`, so total MoE parameters match the dense baseline. We're comparing routing strategy, not parameter count.

---

## Metrics Tracked

| Metric | Why it matters |
|---|---|
| Test perplexity | Primary quality measure |
| Expert utilization entropy | Load balance across experts |
| Token drop rate | Expert Choice only — fraction of unrouted tokens |
| Router logit magnitude | What z-loss directly controls |
| Loss curve stability | Some routers oscillate early |
| Convergence speed | Steps to target perplexity |
| Routing jitter | Do tokens consistently route to the same expert? |
| Router heatmaps | Expert specialization patterns |

---

## References

1. Fedus et al. (2021) — *Switch Transformers: Scaling to Trillion Parameter Models*
2. Jiang et al. (2024) — *Mixtral of Experts*
3. Zhou et al. (2022) — *Mixture-of-Experts with Expert Choice Routing*
4. Zoph et al. (2022) — *ST-MoE: Designing Stable and Transferable Sparse Expert Models*
5. Vaswani et al. (2017) — *Attention Is All You Need*
