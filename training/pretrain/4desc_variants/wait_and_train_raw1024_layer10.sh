#!/bin/bash
# Wait for eval processes to finish, then train Raw1024 Layer10

PYTHON=/home/ovais/miniconda/envs/qwen_vl/bin/python
SCRIPT=/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/qformer_4desc_raw1024.py
LOG=/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/raw1024_layer10_seed42.log

echo "$(date) — Waiting for eval_baseline_once.py processes to finish..."

while pgrep -f "eval_baseline_once.py" > /dev/null; do
    COUNT=$(pgrep -f "eval_baseline_once.py" | wc -l)
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "$(date '+%H:%M:%S') — $COUNT evals still running | ${FREE} MiB free"
    sleep 30
done

echo "$(date) — Evals done. Launching Raw1024 Layer10 training..."
$PYTHON $SCRIPT --layer 10 --seed 42 > $LOG 2>&1
echo "$(date) — Training complete. Check: $LOG"
