#!/bin/bash
# ============================================================
# Run all 6 Linear-50 layer variants × 2 seeds in pairs
# ============================================================

PYTHON="/home/ovais/miniconda/envs/qwen_vl/bin/python"
SCRIPT_DIR="/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "  Orchestrator: Multi-Seed Linear-50 AttnPool Training"
echo "  Running 2 jobs concurrently."
echo "============================================================"
echo ""

LAYERS=(2 4 6 8 10 12)
SEEDS=(42 123)

JOBS=()
for SEED in "${SEEDS[@]}"; do
    for LAYER in "${LAYERS[@]}"; do
        JOBS+=("${LAYER}:${SEED}")
    done
done

IDX=0
TOTAL=${#JOBS[@]}

while [ $IDX -lt $TOTAL ]; do
    JOB1="${JOBS[$IDX]}"
    JOB2=""
    if [ $((IDX + 1)) -lt $TOTAL ]; then
        JOB2="${JOBS[$((IDX + 1))]}"
    fi

    # --- JOB 1 ---
    LAYER1="${JOB1%%:*}"
    SEED1="${JOB1##*:}"
    
    LOG1="${LOG_DIR}/linear50_attn_4desc_layer${LAYER1}_seed${SEED1}.log"
    echo "  Job 1: Layer ${LAYER1}, Seed ${SEED1} → ${LOG1}"
    $PYTHON -u "${SCRIPT_DIR}/qformer_4desc_layer${LAYER1}.py" --seed ${SEED1} > "$LOG1" 2>&1 &
    PID1=$!

    # --- JOB 2 ---
    PID2=""
    if [ -n "$JOB2" ]; then
        LAYER2="${JOB2%%:*}"
        SEED2="${JOB2##*:}"
        
        LOG2="${LOG_DIR}/linear50_attn_4desc_layer${LAYER2}_seed${SEED2}.log"
        echo "  Job 2: Layer ${LAYER2}, Seed ${SEED2} → ${LOG2}"
        $PYTHON -u "${SCRIPT_DIR}/qformer_4desc_layer${LAYER2}.py" --seed ${SEED2} > "$LOG2" 2>&1 &
        PID2=$!
    fi

    echo "  PIDs: ${PID1} ${PID2}"
    echo "════════════════════════════════════════════════════════════"

    wait $PID1
    EXIT1=$?
    echo "[$(date '+%H:%M:%S')] Job 1 (Layer $LAYER1 seed $SEED1) finished (exit: ${EXIT1})"

    if [ -n "$PID2" ]; then
        wait $PID2
        EXIT2=$?
        echo "[$(date '+%H:%M:%S')] Job 2 (Layer $LAYER2 seed $SEED2) finished (exit: ${EXIT2})"
    fi

    echo ""
    IDX=$((IDX + 2))
done

echo "============================================================"
echo "[$(date '+%H:%M:%S')] ✓ All Linear-50 runs complete!"
echo "============================================================"
