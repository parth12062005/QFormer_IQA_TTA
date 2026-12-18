#!/usr/bin/env python3
"""
1. Print the download links from jiquan123/AIGIQA4K README.
2. Download AGIQA-3K.zip from chaofengc/IQA-PyTorch-Datasets and extract 800 random images (seed=42)
   matched against the held-out A3K test + val split CSVs (or full A3K).
"""

import os
import zipfile
import shutil
import urllib.request
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

SEED = 42
A3K_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A3K_new"
A3K_OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
A3K_IMG_DIR = os.path.join(A3K_OUT_DIR, "images")
os.makedirs(A3K_IMG_DIR, exist_ok=True)


def main():
    # 1. Print full jiquan123/AIGIQA4K README
    url = "https://raw.githubusercontent.com/jiquan123/AIGIQA4K/main/README.md"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
            print("\n--- GitHub jiquan123/AIGIQA4K README (Part 2) ---\n", txt[2000:], flush=True)
    except Exception as e:
        print(f"GitHub error: {e}", flush=True)

    # 2. Download AGIQA-3K.zip from chaofengc/IQA-PyTorch-Datasets
    print("\nDownloading AGIQA-3K.zip from chaofengc/IQA-PyTorch-Datasets...", flush=True)
    zip_path = hf_hub_download(
        repo_id="chaofengc/IQA-PyTorch-Datasets",
        filename="AGIQA-3K.zip",
        repo_type="dataset",
    )
    print(f"Downloaded AGIQA-3K.zip to {zip_path}", flush=True)

    raw_extract_dir = os.path.join(A3K_OUT_DIR, "raw_unzip")
    os.makedirs(raw_extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_extract_dir)

    # Map basename -> full path
    file_map = {}
    for root, _, files in os.walk(raw_extract_dir):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                file_map[f] = os.path.join(root, f)
    print(f"Found {len(file_map)} images in AGIQA-3K.zip", flush=True)

    # Load held-out Test (597) + Val (298) = 895 rows first
    df_test = pd.read_csv(os.path.join(A3K_SPLIT_DIR, "a3k_test_full_gen_responses_PT1_normalized.csv"))
    df_val = pd.read_csv(os.path.join(A3K_SPLIT_DIR, "a3k_val_full_gen_responses_PT1_normalized.csv"))
    df_test.columns = df_test.columns.str.strip()
    df_val.columns = df_val.columns.str.strip()
    df_pool = pd.concat([df_test, df_val], ignore_index=True)
    df_pool["image_name"] = df_pool["image_name"].astype(str).str.strip()
    df_pool = df_pool[df_pool["image_name"].isin(file_map)].drop_duplicates(subset=["image_name"]).reset_index(drop=True)
    print(f"Valid held-out (test+val) A3K rows with images on disk: {len(df_pool)}", flush=True)

    rng = np.random.default_rng(SEED)
    idx_800 = np.sort(rng.choice(len(df_pool), size=800, replace=False))
    df_800 = df_pool.iloc[idx_800].reset_index(drop=True)

    for nm in df_800["image_name"]:
        src = file_map[nm]
        dst = os.path.join(A3K_IMG_DIR, nm)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    df_800["pt1_gen_answer"] = df_800["gen_answer"]
    base_csv = os.path.join(A3K_OUT_DIR, "a3k_800_base.csv")
    df_800.to_csv(base_csv, index=False)
    print(f"Saved 800 random A3K images to {A3K_IMG_DIR} and metadata to {base_csv}", flush=True)
    print(df_800[["image_name", "prompt", "gt_score"]].head(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
