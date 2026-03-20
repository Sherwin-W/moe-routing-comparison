# Mixture-of-Experts Routing Strategy Comparison

**CS273P Final Project**  
**Sherwin Wang — University of California, Irvine**

This repository contains the code, experiments, and analysis for a graduate-level project comparing **three Mixture-of-Experts (MoE) routing strategies** in a small-scale decoder-only transformer for language modeling:

- **Token Choice (top-k with auxiliary load balancing)**
- **Expert Choice (capacity-constrained top-k tokens per expert)**
- **Auxiliary-Free Routing with z-loss**

All routing strategies are compared against a **dense transformer baseline** under approximately matched parameter budgets so that the study isolates the effect of the **routing mechanism itself**, not raw model size.

---

## 1. Project Summary

Mixture-of-Experts layers replace a single dense feed-forward block with multiple expert feed-forward networks and a router that decides which experts process each token. This allows the model to increase total parameter capacity without activating every parameter for every token.

The main question in this project is:

> **Which routing strategy gives the best tradeoff between language-model quality, load balance, and interpretable expert specialization in a controlled small-model setting?**

To answer that question, this project evaluates the three routers above on **WikiText-2** using a 6-layer decoder-only transformer with GPT-2 tokenization and sequence length 256.

---

## 2. Main Findings

### Best overall router: **Token Choice**

Among the 8-expert models, **token-choice routing achieved the best overall language-model quality**. It slightly outperformed both the dense baseline and the auxiliary-free z-loss variant, while also maintaining near-uniform expert utilization and clear expert specialization.

### Expert Choice was balanced, but underperformed

**Expert-choice routing achieved the highest utilization entropy**, meaning experts were used very evenly. However, it also produced a **high token-drop rate (~37%)**, which significantly hurt perplexity. In other words, balancing expert load alone was not enough; too many tokens were left without expert processing.

### Auxiliary-Free z-loss was viable, but not best

The **z-loss router trained successfully without an explicit auxiliary balancing loss**, showing that auxiliary-free routing can work in practice. Still, its routing distribution was more concentrated and less semantically clean than token choice, and its final perplexity was slightly worse.

### Scaling result: 32 experts performed best in the ablation

A follow-up scaling ablation with the best router showed that **32 experts achieved the strongest test perplexity** among the tested counts {4, 8, 16, 32}. Routing entropy increased nearly in line with the theoretical maximum as expert count increased, showing that the model continued to use larger expert sets effectively.

---

## 3. Final Experimental Setup

### Dataset

The final implementation uses **WikiText-2**.

> Note: the original project proposal targeted WikiText-103, but the final experiments used WikiText-2 because it was more practical for repeated Colab-scale training and analysis.

Dataset loading is handled through Hugging Face Datasets:

```python
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-v1")
```

### Model Configuration

| Component | Value |
|---|---:|
| Architecture | Decoder-only transformer |
| Layers | 6 |
| Attention heads | 8 |
| Embedding dimension | 256 |
| Sequence length | 256 |
| Tokenizer | GPT-2 BPE |
| Vocabulary size | 50,257 |
| Dense FFN hidden dimension | 1024 |
| MoE experts (main comparison) | 8 |
| Training duration | 10 epochs |

### Fairness Constraint

To keep comparisons fair, each MoE expert uses a hidden dimension scaled roughly as:

```python
expert_hidden_dim = dense_ffn_dim / num_experts
```

This keeps the total feed-forward parameter budget approximately aligned with the dense baseline. The project is therefore comparing **routing strategy**, not simply giving MoE models more total capacity for free.

---

## 4. Routing Strategies Compared

| Strategy | Mechanism | Strength | Main drawback |
|---|---|---|---|
| **Token Choice** | Each token selects its top-k experts | Strong quality + clear specialization | Requires auxiliary load-balancing term |
| **Expert Choice** | Each expert selects its top-k tokens under fixed capacity | Balanced utilization by construction | Can drop many tokens |
| **Aux-Free (z-loss)** | Token-choice style routing regularized with z-loss | Removes balancing-loss hyperparameter | More concentrated routing, slightly worse quality |
| **Dense Baseline** | Standard transformer FFN | Stable reference point | No expert specialization or sparse scaling |

---

## 5. Key Results

### 8-Expert Main Comparison

Approximate final validation/test perplexities from the final run:

| Model | Final PPL (approx.) | Interpretation |
|---|---:|---|
| **Token Choice** | **~70** | Best overall |
| Dense Baseline | ~71 | Strong reference |
| Aux-Free (z-loss) | ~72 | Competitive, but slightly worse |
| Expert Choice | ~94 | Lowest quality despite balanced utilization |

### Routing Entropy

For 8 experts, the maximum possible expert-utilization entropy is:

```python
log(8) ≈ 2.08
```

Observed behavior:

- **Token Choice:** converged near the maximum
- **Expert Choice:** also near maximum by construction
- **z-loss:** clearly lower (~1.85–1.86), indicating more concentrated routing

### Expert Choice Token Drop Rate

Expert-choice routing stabilized at a **token-drop rate around 0.37**, meaning roughly **37% of tokens were not selected by any expert**. This is the main reason it underperformed despite excellent load balance.

---

## 6. Specialization Analysis

One of the most interesting parts of the project is that experts developed recognizable specialization patterns even at modest scale.

Tokens were grouped into broad categories:

- punctuation
- numbers
- function words
- proper nouns
- content words

### What emerged

#### Token Choice
- Numbers strongly specialized to one expert
- Function words clustered across a small subset of experts
- Proper nouns and punctuation showed distinct preferences
- Overall pattern was the cleanest and most interpretable

#### Expert Choice
- Also showed strong specialization
- In some cases specialization was even sharper than token choice
- But good specialization did **not** translate into good perplexity because capacity constraints caused heavy token dropping

#### z-loss
- Specialization existed, but was more concentrated around fewer experts
- This matched the lower entropy seen in the training curves

This supports one of the report's main conclusions:

> **Load balance and specialization are useful diagnostics, but neither alone guarantees the best language-model quality.**

---

## 7. Scaling Ablation

After identifying **token choice** as the best router in the main comparison, the project ran an expert-count sweep with:

- 4 experts
- 8 experts
- 16 experts
- 32 experts

Approximate results:

| Experts | Test PPL (approx.) | Entropy (approx.) |
|---|---:|---:|
| 4 | 69.5 | 1.38 |
| 8 | 70.6 | 2.07 |
| 16 | 75.0 | 2.76 |
| 32 | **66.2** | 3.45 |

### Takeaway

Entropy increased almost exactly with the theoretical maximum as the expert count rose, showing that the router continued to use the larger expert pool effectively. Performance was **not monotonic**, but **32 experts performed best overall** in this ablation.

---

## 8. Repository Structure

```text
moe-routing-comparison/
├── models/
│   ├── transformer.py
│   ├── moe_layer.py
│   ├── moe_transformer.py
│   └── routers/
│       ├── token_choice.py
│       ├── expert_choice.py
│       └── zloss.py
├── training/
│   ├── train.py
│   ├── data.py
│   └── metrics.py
├── experiments/
│   ├── sanity_check.py
│   ├── run_baseline.sh
│   ├── run_main_comparison.sh
│   └── run_scaling_ablation.sh
├── analysis/
│   ├── heatmaps.py
│   ├── stability.py
│   └── plots.py
├── notebooks/
│   └── demo.ipynb
├── results/
│   ├── figures/
│   └── tables/
├── requirements.txt
└── README.md
```

---

## 9. Setup

```bash
git clone https://github.com/Sherwin-W/moe-routing-comparison.git
cd moe-routing-comparison
pip install -r requirements.txt
```

### Recommended hardware

The experiments were designed around **Google Colab T4** usage. Full training runs were intended to be practical in a course-project environment rather than at production scale.

---

## 10. How to Run

### Sanity check

```bash
python experiments/sanity_check.py
```

This verifies that:
- losses decrease,
- no NaNs appear,
- routers produce non-degenerate assignments,
- entropy is non-zero.

### Train dense baseline

```bash
bash experiments/run_baseline.sh
```

### Train main routing comparison

```bash
bash experiments/run_main_comparison.sh
```

### Run scaling ablation

```bash
bash experiments/run_scaling_ablation.sh token_choice
```

---

## 11. Demo / Analysis Notebook

```bash
jupyter notebook notebooks/demo.ipynb
```

The notebook is intended to reproduce the main analysis artifacts from the project, including:

- loss curves
- validation perplexity curves
- expert-utilization entropy
- token-drop-rate analysis
- routing heatmaps by token category
- qualitative token-to-expert routing visualizations
- scaling-ablation plots

---

## 12. Interpreting Expert Choice Capacity

Expert-choice routing enforces balance by assigning a fixed token budget to each expert:

```python
capacity = int((sequence_length / num_experts) * capacity_factor)
```

For example, with 256 tokens, 8 experts, and a capacity factor of 1.25:

```python
capacity = int((256 / 8) * 1.25) = 40
```

That means each expert may select up to 40 tokens.

This gives the router some slack, but if too many tokens are still left unmatched, the model's quality suffers. In this project, expert choice remained balanced but dropped too many tokens, which is why it underperformed.

---

## 13. Why This Project Matters

This project is small compared with production MoE systems, but it still demonstrates several important ideas from modern sparse language models:

- sparse activation can create meaningful expert specialization,
- router design strongly affects quality,
- balanced utilization does not automatically imply better performance,
- auxiliary-free routing is viable but not always optimal,
- scaling expert count changes both entropy and downstream quality.

The project therefore serves as a compact empirical study of a question that matters in much larger MoE systems: **how should sparse capacity be allocated across tokens?**

---

## 14. Limitations

This repository reflects a course project, so several limitations are important:

- experiments were run at modest scale,
- the final dataset was WikiText-2 rather than WikiText-103,
- the study appears to use a single seed,
- results are focused on model quality and routing behavior rather than full throughput/system benchmarks,
- some values reported in the paper are rounded from saved plots.

---

## 15. Future Work

Natural next steps include:

- reducing expert-choice token drop rate through better capacity scheduling,
- trying adaptive or soft-capacity expert-choice variants,
- adding multi-seed evaluations,
- measuring throughput and compute efficiency directly,
- extending the comparison to larger datasets and larger models,
- testing whether z-loss becomes more competitive at larger scale.

---

## 16. References

1. Vaswani et al. (2017), *Attention Is All You Need*  
2. Fedus et al. (2021), *Switch Transformers: Scaling to Trillion Parameter Models*  
3. Zhou et al. (2022), *Mixture-of-Experts with Expert Choice Routing*  
4. Zoph et al. (2022), *ST-MoE: Designing Stable and Transferable Sparse Expert Models*  
5. Jiang et al. (2024), *Mixtral of Experts*  

---

## 17. Paper

The full project paper summarizes the experimental design, results, and discussion in a more formal format. If you are reading this repository for class evaluation, the README is the quick overview and the paper is the complete write-up.
