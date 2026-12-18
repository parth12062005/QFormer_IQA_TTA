#!/usr/bin/env python3
"""Download MizzenAI/HPDv3 metadata and benchmark JSON files."""
import os
from huggingface_hub import hf_hub_download, HfApi

OUT_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3"
os.makedirs(OUT_DIR, exist_ok=True)

REPO_ID = "MizzenAI/HPDv3"
api = HfApi()

files = [
    "README.md",
    "test.json",
    "train.json",
    "all.json",
    "imagereward.json",
    "pickapic.json",
]

tree = list(api.list_repo_tree(REPO_ID, repo_type="dataset", recursive=True))
for item in tree:
    path = getattr(item, "path", "")
    if path.startswith("benchmark/") and path.endswith(".json"):
        files.append(path)

print(f"Downloading {len(files)} metadata/split files to {OUT_DIR}...")
for fname in files:
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=fname,
        local_dir=OUT_DIR,
    )
    sz_mb = os.path.getsize(local_path) / (1024 * 1024)
    print(f"  [OK] {fname} ({sz_mb:.2f} MB) -> {local_path}")

print("Metadata download complete.")
