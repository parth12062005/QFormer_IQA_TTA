#!/usr/bin/env python3
import os
import subprocess
import zipfile

DEST_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/HADM"
os.makedirs(DEST_DIR, exist_ok=True)
ZIP_PATH = os.path.join(DEST_DIR, "human_artifact_dataset.zip")
URL = "https://www.dropbox.com/scl/fi/823u0q183t0oamaxcg4qv/human_artifact_dataset.zip?rlkey=nbz2vvg14av43h66ac1p7kbvb&st=9e8q0gcf&dl=1"

if not os.path.exists(ZIP_PATH) or os.path.getsize(ZIP_PATH) < 10_000_000:
    print(f"Downloading HADM dataset -> {ZIP_PATH} ...")
    subprocess.run(
        ["curl", "-L", "--fail", "--retry", "3", "-o", ZIP_PATH, URL],
        check=True,
    )
print(f"Downloaded zip size: {os.path.getsize(ZIP_PATH) / (1024**2):.2f} MB")

print("Extracting human_artifact_dataset.zip ...")
with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(DEST_DIR)

print("Extracted contents:", os.listdir(DEST_DIR))
for root, dirs, files in os.walk(DEST_DIR):
    rel = os.path.relpath(root, DEST_DIR)
    if rel.count(os.sep) <= 2:
        print(f"  [{rel}] dirs={dirs[:10]} files_count={len(files)} sample={files[:5]}")
