#!/bin/bash
# Task 12: Scaling ablation — 4 / 8 / 16 / 32 experts
# Uses the best-performing router from Task 11.
# Adjust STRATEGY below based on your results.
# Same total parameters each time (d_expert = d_ff / num_experts).

echo "========================================="
echo " Expert Count Scaling Ablation"
echo "========================================="

# Set this to your best router from the main comparison
STRATEGY=${1:-"token_choice"}
EPOCHS=5
BATCH=32
SEQ=256
LR=3e-4

echo "Using routing strategy: $STRATEGY"
echo ""

for NUM_EXPERTS in 4 8 16 32; do
    echo "[Ablation] $NUM_EXPERTS experts..."
    echo "---------------------------------------------------------"
    python training/train.py \
        --model_type moe \
        --routing_strategy $STRATEGY \
        --num_experts $NUM_EXPERTS \
        --num_epochs $EPOCHS \
        --batch_size $BATCH \
        --seq_len $SEQ \
        --lr $LR \
        --top_k 2 \
        --capacity_factor 1.25 \
        --aux_loss_weight 0.01 \
        --zloss_weight 0.001 \
        --log_every 50 \
        --eval_every 500 \
        --save_checkpoints
    echo ""
done

echo "========================================="
echo " Scaling ablation complete."
echo " Plot perplexity vs. expert count and"
echo " utilization entropy vs. expert count."
echo "========================================="
