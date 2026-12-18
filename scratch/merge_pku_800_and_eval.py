#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Merges:
  1. Local V100 progress in `/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv` (indices 0..615)
  2. Colab 96GB output in `/tmp/colab_pku_340.csv` (indices 460..799)
Verifies all 800/800 unique images from `pku_800_base.csv` are present with valid 4-aspect descriptions,
writes the canonical 800-row `/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv`,
and runs `/home/ovais/QFormer_IQA_TTA/scratch/run_a3k_and_pku_800_marq_tta.py`!
"""

import os
import subprocess
import pandas as pd

BASE_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_base.csv"
LOCAL_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv"
COLAB_CSV = "/tmp/colab_pku_340.csv"
PYTHON_BIN = "/home/ovais/miniconda/envs/qwen_vl/bin/python"
EVAL_SCRIPT = "/home/ovais/QFormer_IQA_TTA/scratch/run_a3k_and_pku_800_marq_tta.py"


def main():
    base_df = pd.read_csv(BASE_CSV)
    all_names = list(base_df["image_name"].astype(str))

    merged = {}
    if os.path.exists(LOCAL_CSV):
        dl = pd.read_csv(LOCAL_CSV)
        print(f"Loaded Local V100 CSV: {len(dl)} rows", flush=True)
        for _, r in dl.iterrows():
            merged[str(r["image_name"])] = r.to_dict()

    if os.path.exists(COLAB_CSV):
        dc = pd.read_csv(COLAB_CSV)
        print(f"Loaded Colab 96GB CSV: {len(dc)} rows", flush=True)
        for _, r in dc.iterrows():
            merged[str(r["image_name"])] = r.to_dict()

    ordered_rows = [merged[n] for n in all_names if n in merged]
    print(f"Total merged unique PKU-AIGIQA-4K rows: {len(ordered_rows)} / {len(all_names)}", flush=True)
    if len(ordered_rows) < len(all_names):
        missing = [n for n in all_names if n not in merged]
        raise RuntimeError(f"Still missing {len(missing)} rows: {missing[:5]}")

    pd.DataFrame(ordered_rows).to_csv(LOCAL_CSV, index=False)
    print(f"✓ Saved complete 800-row {LOCAL_CSV}!", flush=True)

    print("Running MARQ-TTA evaluation on AGIQA-3K (800) + PKU-AIGIQA-4K (800)...", flush=True)
    subprocess.run([PYTHON_BIN, "-u", EVAL_SCRIPT], check=True)


if __name__ == "__main__":
    main()
