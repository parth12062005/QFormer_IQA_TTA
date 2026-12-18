#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Sequential Runner for PKU-AIGIQA-4K (800):
  1. Runs `generate_pku_800_qwen8b_and_llama11b.py` (Pass 1 Qwen3-VL-8B + Pass 2 Llama-3.2-11B on PKU-AIGIQA-4K 800).
  2. Runs `run_a3k_and_pku_800_marq_tta.py` to evaluate & save combined `AGIQA-3K (800)` + `PKU-AIGIQA-4K (800)` MARQ-TTA results.
"""

import subprocess

PYTHON_BIN = "/home/ovais/miniconda/envs/qwen_vl/bin/python"
PKU_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/generate_pku_800_qwen8b_and_llama11b.py"
EVAL_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/run_a3k_and_pku_800_marq_tta.py"


def main():
    print("\n[AutoChain] Step B: Running Pass 1 (Qwen3-VL-8B) + Pass 2 (Llama-3.2-11B) on PKU-AIGIQA-4K (800)...", flush=True)
    subprocess.run([PYTHON_BIN, "-u", PKU_SCRIPT], check=True)

    print("\n[AutoChain] Step C: Running Final MARQ-TTA on both AGIQA-3K (800) and PKU-AIGIQA-4K (800)...", flush=True)
    subprocess.run([PYTHON_BIN, "-u", EVAL_SCRIPT], check=True)
    print("\n[AutoChain] ✓ ALL STAGES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
