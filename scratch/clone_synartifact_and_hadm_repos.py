#!/usr/bin/env python3
import os
import subprocess

BASE = "/home/ovais/QFormer_IQA_TTA/dataset"
os.makedirs(BASE, exist_ok=True)

repos = [
    ("SynArtifact_repo", "https://github.com/BBBiiinnn/SynArtifact.git"),
    ("HADM_repo", "https://github.com/wangkaihong/HADM.git"),
]

for name, url in repos:
    dest = os.path.join(BASE, name)
    if not os.path.exists(dest):
        print(f"Cloning {url} -> {dest} ...")
        subprocess.run(["git", "clone", "--depth", "1", url, dest], check=True)
    else:
        print(f"Already exists: {dest}")
    print(f"\n=== Directory listing of {dest} ===")
    for root, dirs, files in os.walk(dest):
        if ".git" in root:
            continue
        rel = os.path.relpath(root, dest)
        print(f"  [{rel}] dirs={dirs[:10]} files_count={len(files)} sample_files={files[:8]}")
    readme = os.path.join(dest, "README.md")
    if os.path.exists(readme):
        print(f"\n=== README.md of {name} ===")
        with open(readme, "r", encoding="utf-8", errors="ignore") as f:
            print(f.read()[:6000])
