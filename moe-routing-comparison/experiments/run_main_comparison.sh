#!/bin/bash
# Task 11: Run all three routers at matched parameter count with 8 experts
# These are your headline results.

echo "========================================="
echo " MoE Router Comparison — Main Experiment"
echo "========================================="

# Shared config
EPOCHS=5
BATCH=32
SEQ=256
LR=3e-4
EXPERTS=8

echo ""
echo "[1/3] Token Choice (top-2) with aux load-balancing loss..."
echo "---------------------------------------------------------"
python training/train.py \
    --model_type moe \
    --routing_strategy token_choice \
    --num_experts $EXPERTS \
    --num_epochs $EPOCHS \
    --batch_size $BATCH \
    --seq_len $SEQ \
    --lr $LR \
    --top_k 2 \
    --aux_loss_weight 0.01 \
    --log_every 50 \
    --eval_every 500 \
    --save_checkpoints

echo ""
echo "[2/3] Expert Choice with capacity factor 1.25..."
echo "---------------------------------------------------------"
python training/train.py \
    --model_type moe \
    --routing_strategy expert_choice \
    --num_experts $EXPERTS \
    --num_epochs $EPOCHS \
    --batch_size $BATCH \
    --seq_len $SEQ \
    --lr $LR \
    --capacity_factor 1.25 \
    --log_every 50 \
    --eval_every 500 \
    --save_checkpoints

echo ""
echo "[3/3] Auxiliary-Free with z-loss..."
echo "---------------------------------------------------------"
python training/train.py \
    --model_type moe \
    --routing_strategy zloss \
    --num_experts $EXPERTS \
    --num_epochs $EPOCHS \
    --batch_size $BATCH \
    --seq_len $SEQ \
    --lr $LR \
    --top_k 2 \
    --zloss_weight 0.001 \
    --log_every 50 \
    --eval_every 500 \
    --save_checkpoints

echo ""
echo "========================================="
echo " All three routing experiments complete."
echo " Results saved to results/ directory."
echo "========================================="
