#!/bin/bash

# Simple Linear 4-Desc Layer-Wise Training Sweep
# Runs 2 layers concurrently (each takes ~15-20min per epoch on V100)

PYTHON_EXEC="/home/ovais/miniconda/envs/qwen_vl/bin/python"
SCRIPT_PATH="/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/qformer_4desc_simplelinear.py"
LOG_DIR="/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants"
SEED=42

echo "=========================================="
echo " Simple Linear 4-Desc Training Sweep"
echo " Layers: 2, 4, 6, 8, 10, 12 (2 concurrent)"
echo " Seed: $SEED"
echo "=========================================="

echo "[Batch 1/3] Starting Layers 2 and 4..."
$PYTHON_EXEC $SCRIPT_PATH --layer 2 --seed $SEED > "${LOG_DIR}/simplelinear_layer2_train.log" 2>&1 &
$PYTHON_EXEC $SCRIPT_PATH --layer 4 --seed $SEED > "${LOG_DIR}/simplelinear_layer4_train.log" 2>&1 &
wait
echo "[Batch 1/3] Completed Layers 2 and 4."

echo "[Batch 2/3] Starting Layers 6 and 8..."
$PYTHON_EXEC $SCRIPT_PATH --layer 6 --seed $SEED > "${LOG_DIR}/simplelinear_layer6_train.log" 2>&1 &
$PYTHON_EXEC $SCRIPT_PATH --layer 8 --seed $SEED > "${LOG_DIR}/simplelinear_layer8_train.log" 2>&1 &
wait
echo "[Batch 2/3] Completed Layers 6 and 8."

echo "[Batch 3/3] Starting Layers 10 and 12..."
$PYTHON_EXEC $SCRIPT_PATH --layer 10 --seed $SEED > "${LOG_DIR}/simplelinear_layer10_train.log" 2>&1 &
$PYTHON_EXEC $SCRIPT_PATH --layer 12 --seed $SEED > "${LOG_DIR}/simplelinear_layer12_train.log" 2>&1 &
wait
echo "[Batch 3/3] Completed Layers 10 and 12."

echo "=========================================="
echo "Training Sweep Completed Successfully!"
echo "=========================================="
