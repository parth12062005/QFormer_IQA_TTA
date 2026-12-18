#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

cd /home/ovais/QFormer_IQA_TTA/scratch

MODELS=(
    "Qwen/Qwen3-VL-8B-Instruct"
    "alpindale/Llama-3.2-11B-Vision-Instruct"
    "mistralai/Pixtral-12B-2409"
    "OpenGVLab/InternVL3-8B"
    "THUDM/GLM-4.6V-Flash"
)

for model in "${MODELS[@]}"; do
    echo "====================================="
    echo "Starting $model..."
    echo "====================================="
    /home/ovais/miniconda/envs/qwen_vl/bin/python run_all_evalmi_4desc.py --model "$model"
done
