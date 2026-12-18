import os
import torch
import warnings
from transformers import AutoProcessor, AutoModelForCausalLM, AutoModel
warnings.filterwarnings("ignore")

models = [
    "Qwen/Qwen3-VL-8B-Instruct",
    "alpindale/Llama-3.2-11B-Vision-Instruct",
    "OpenGVLab/InternVL3-8B",
    "THUDM/GLM-4.6V-Flash",
    "mistralai/Pixtral-12B-2409"
]

for model_id in models:
    print(f"\n--- Testing processor for {model_id} ---")
    try:
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("Success!")
    except Exception as e:
        print(f"Failed: {e}")
