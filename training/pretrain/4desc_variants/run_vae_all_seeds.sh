#!/bin/bash
# ============================================================
# Run all 6 layer variants × 2 seeds for VAE Embeddings
# Waits for each pair to finish before starting the next
# ============================================================

PYTHON="/home/ovais/miniconda/envs/qwen_vl/bin/python"
SCRIPT_DIR="/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"

LAYERS=(2 4 6 8 10 12)
SEEDS=(42 123)

echo "============================================================"
echo "  VAE Multi-Seed Training Orchestrator"
echo "  Layers: ${LAYERS[*]}"
echo "  Seeds:  ${SEEDS[*]}"
echo "  Pairs:  2 concurrent jobs per round"
echo "============================================================"
echo ""

# Wait for any existing qformer_4desc processes to finish
echo "[$(date '+%H:%M:%S')] Checking for running qformer_4desc processes..."
while pgrep -f "qformer_4desc" > /dev/null 2>&1; do
    echo "[$(date '+%H:%M:%S')] Existing training processes detected. Waiting 60s..."
    sleep 60
done
echo "[$(date '+%H:%M:%S')] GPU is clear. Starting runs."
echo ""

# Build the job list: (layer, seed) pairs
JOBS=()
for SEED in "${SEEDS[@]}"; do
    for LAYER in "${LAYERS[@]}"; do
        JOBS+=("${LAYER}:${SEED}")
    done
done

# Run jobs in pairs of 2
IDX=0
TOTAL=${#JOBS[@]}

while [ $IDX -lt $TOTAL ]; do
    # Pick up to 2 jobs
    JOB1="${JOBS[$IDX]}"
    JOB2=""
    if [ $((IDX + 1)) -lt $TOTAL ]; then
        JOB2="${JOBS[$((IDX + 1))]}"
    fi

    # Parse job 1
    LAYER1="${JOB1%%:*}"
    SEED1="${JOB1##*:}"
    LOG1="${LOG_DIR}/vae_layer${LAYER1}_seed${SEED1}.log"

    echo "════════════════════════════════════════════════════════════"
    echo "[$(date '+%H:%M:%S')] Starting pair $((IDX/2 + 1))/$((TOTAL/2))..."
    echo "  Job 1: VAE Layer ${LAYER1}, Seed ${SEED1} → ${LOG1}"

    $PYTHON -u "${SCRIPT_DIR}/qformer_4desc_vae.py" --seed ${SEED1} --layer ${LAYER1} \
        > "$LOG1" 2>&1 &
    PID1=$!

    PID2=""
    if [ -n "$JOB2" ]; then
        LAYER2="${JOB2%%:*}"
        SEED2="${JOB2##*:}"
        LOG2="${LOG_DIR}/vae_layer${LAYER2}_seed${SEED2}.log"
        echo "  Job 2: VAE Layer ${LAYER2}, Seed ${SEED2} → ${LOG2}"

        $PYTHON -u "${SCRIPT_DIR}/qformer_4desc_vae.py" --seed ${SEED2} --layer ${LAYER2} \
            > "$LOG2" 2>&1 &
        PID2=$!
    fi

    echo "  PIDs: ${PID1} ${PID2}"
    echo "════════════════════════════════════════════════════════════"

    # Wait for both to finish
    wait $PID1
    EXIT1=$?
    echo "[$(date '+%H:%M:%S')] VAE Layer ${LAYER1} seed ${SEED1} finished (exit: ${EXIT1})"

    if [ -n "$PID2" ]; then
        wait $PID2
        EXIT2=$?
        echo "[$(date '+%H:%M:%S')] VAE Layer ${LAYER2} seed ${SEED2} finished (exit: ${EXIT2})"
    fi

    echo ""
    IDX=$((IDX + 2))
done

echo "============================================================"
echo "[$(date '+%H:%M:%S')] ✓ All ${TOTAL} VAE runs complete!"
echo "============================================================"
