#!/usr/bin/env python3
"""
Extract 1,000 random samples (seed=42) from locally cached Exploration/richhf_18k_with_images parquet shards.
Strictly uses `overall_score` as `gt_score` and `caption` as `prompt`.
"""

import os
import io
import glob
import numpy as np
import pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download

SEED = 42
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k"
IMG_DIR = os.path.join(OUT_DIR, "images")
META_CSV = os.path.join(OUT_DIR, "richhf_1k_base.csv")
os.makedirs(IMG_DIR, exist_ok=True)


def extract_pil_image(img_val):
    if isinstance(img_val, Image.Image):
        return img_val.convert("RGB")
    if isinstance(img_val, dict):
        if "bytes" in img_val and img_val["bytes"] is not None:
            return Image.open(io.BytesIO(img_val["bytes"])).convert("RGB")
        if "path" in img_val and img_val["path"] and os.path.exists(img_val["path"]):
            return Image.open(img_val["path"]).convert("RGB")
    if isinstance(img_val, (bytes, bytearray)):
        return Image.open(io.BytesIO(img_val)).convert("RGB")
    return None


def main():
    repo_id = "Exploration/richhf_18k_with_images"
    pq_shards = [
        "data/test-00000-of-00001.parquet",
        "data/train-00000-of-00006.parquet",
    ]
    dfs = []
    for shard in pq_shards:
        local_pq = hf_hub_download(
            repo_id=repo_id,
            filename=shard,
            repo_type="dataset",
            local_files_only=True,
        )
        d = pd.read_parquet(local_pq, columns=["filename", "caption", "overall_score", "image"])
        print(f"Loaded shard {shard}: {len(d)} rows", flush=True)
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["image", "overall_score", "caption"]).reset_index(drop=True)
    print(f"Total valid rows across shards: {len(df)}", flush=True)

    n_sample = 1000
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(df), size=n_sample, replace=False)
    sampled_df = df.iloc[indices].reset_index(drop=True)

    raw_scores = sampled_df["overall_score"].astype(float).values
    print(
        f"Sampled 1,000 rows (seed={SEED}) | overall_score: min={np.min(raw_scores):.4f}, "
        f"max={np.max(raw_scores):.4f}, mean={np.mean(raw_scores):.4f}, std={np.std(raw_scores):.4f}",
        flush=True,
    )

    rows = []
    for i in range(n_sample):
        row = sampled_df.iloc[i]
        im = extract_pil_image(row["image"])
        if im is None:
            continue
        img_name = f"richhf_{i:04d}.png"
        img_path = os.path.join(IMG_DIR, img_name)
        im.save(img_path)
        prompt_str = str(row["caption"]).strip()
        rows.append({
            "image_name": img_name,
            "orig_filename": str(row["filename"]),
            "prompt": prompt_str,
            "gt_score": float(row["overall_score"]),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(META_CSV, index=False)
    print(f"\nSuccessfully saved {len(out_df)} images to {IMG_DIR} and metadata to {META_CSV}", flush=True)
    print(out_df.head(5).to_string(), flush=True)


if __name__ == "__main__":
    main()
