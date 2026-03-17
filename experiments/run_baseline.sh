#!/bin/bash
# Task 5: Train dense baseline and record all metrics
# Expected: ~1 hour on Colab T4

echo "========================================="
echo " Training Dense Baseline Transformer"
echo "========================================="

python training/train.py \
    --model_type dense \
    --num_epochs 5 \
    --batch_size 32 \
    --seq_len 256 \
    --lr 3e-4 \
    --weight_decay 0.01 \
    --grad_clip 1.0 \
    --log_every 50 \
    --eval_every 500 \
    --save_checkpoints

echo ""
echo "Dense baseline training complete."
echo "Check results/dense_baseline_metrics.json for full history."
