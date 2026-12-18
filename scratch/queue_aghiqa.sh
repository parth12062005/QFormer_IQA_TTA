#!/bin/bash
VLM_PID=1992574

echo "Waiting for Qwen-VL generation (PID: $VLM_PID) to complete..."
while kill -0 $VLM_PID 2>/dev/null; do
    sleep 60
done

echo "Qwen-VL generation complete!"

echo "Extracting 1024D embeddings and reducing to 50D..."
/home/ovais/miniconda/envs/qwen_vl/bin/python /home/ovais/QFormer_IQA_TTA/scratch/extract_cross_linear50.py

echo "Starting TTA sweeps for AGHI-QA on all layers..."
cd /home/ovais/QFormer_IQA_TTA/IIScIntern/tta
nohup ./run_split_1.sh > aghiqa_tta_split_1.log 2>&1 &
nohup ./run_split_2.sh > aghiqa_tta_split_2.log 2>&1 &

echo "TTA sweeps successfully queued in background!"
