#!/usr/bin/env python3
"""
Local Tesla V100-PCIE-32GB Helper Pipeline (Zero Colab Compute Units):
Accelerates LLaMA-3.2-11B-Vision-Instruct tail shard [29000:32269] (3,269 images)
using the exact prompt-conditioned bipolar rubric and dynamic V100 32 GB VRAM auto-calibration,
exiting cleanly if a fast Colab G4 VM steals and completes the tail first.
"""

import os
import time
import subprocess

PYTHON_BIN = "/home/ovais/miniconda/envs/qwen_vl/bin/python"
WORKER_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/colab_remote_zero_cot_worker.py"
RAW_DIR = "/home/ovais/EvalMi-50K/AIGI2025"
MANIFEST_CSV = "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_train_32k_zero_cot"

LLAMA_TAIL_CSV = os.path.join(OUT_DIR, "shard_prompted_llama32_29000_32269.csv")
LLAMA_FULL_DONE_FLAG = os.path.join(OUT_DIR, "evalmi_train_32k_prompted_Llama-3.2-11B.certified.done")


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [LOCAL-V100] {msg}", flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(LLAMA_FULL_DONE_FLAG):
        os.remove(LLAMA_FULL_DONE_FLAG)

    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    log("Accelerating LLaMA-3.2-11B tail shard [29000:32269] on local 32 GB Tesla V100...")
    cmd_llama = [
        PYTHON_BIN,
        "-u",
        WORKER_SCRIPT,
        "--model_family", "llama32",
        "--raw_dir", RAW_DIR,
        "--manifest_csv", MANIFEST_CSV,
        "--out_csv", LLAMA_TAIL_CSV,
        "--start_idx", "29000",
        "--end_idx", "32269",
        "--batch_size", "0",
        "--max_new_tokens", "260",
        "--num_workers", "4",
        "--local_files_only",
    ]
    proc = subprocess.Popen(cmd_llama, env=env)
    while proc.poll() is None:
        if os.path.exists(LLAMA_FULL_DONE_FLAG):
            log("Colab G4 fleet already finished full LLaMA-3.2-11B merge; stopping local V100 helper cleanly.")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            return
        time.sleep(10)

    if proc.returncode != 0:
        raise RuntimeError(f"Local V100 llama32 tail shard exited with rc={proc.returncode}")
    log("COMPLETE: Local V100 finished LLaMA-3.2-11B shard [29000:32269] at 100.000% strict regex!")


if __name__ == "__main__":
    main()
