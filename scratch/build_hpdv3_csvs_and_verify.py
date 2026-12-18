#!/usr/bin/env python3
"""
Builds standardized Q-Former / IQA split CSVs for HPDv3 and verifies extracted images on disk.
Runs 100% offline inside the local workspace.
"""
import os
import sys
import json
import glob
from collections import defaultdict
import pandas as pd

HPDV3_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3"


def build_csvs():
    test_json_path = os.path.join(HPDV3_DIR, "test.json")
    with open(test_json_path, "r") as f:
        test_pairs = json.load(f)

    pair_rows = []
    wins = defaultdict(int)
    totals = defaultdict(int)
    img_meta = {}

    for idx, item in enumerate(test_pairs):
        p1 = str(item["path1"]).strip()
        p2 = str(item["path2"]).strip()
        b1 = os.path.basename(p1)
        b2 = os.path.basename(p2)
        prompt = str(item.get("prompt", "")).strip()
        m1 = str(item.get("model1", "")).strip()
        m2 = str(item.get("model2", "")).strip()

        # In HPDv3, path1 is ALWAYS the human-preferred image.
        # Following HPDv2 split CSV convention: Label1=0 (rank 0 = preferred), Label2=1 (loser).
        pair_rows.append(
            {
                "pair_idx": idx,
                "Prompt": prompt,
                "Image1": b1,
                "Image2": b2,
                "path1": p1,
                "path2": p2,
                "Label1": 0,
                "Label2": 1,
                "preferred": 1,
                "model1": m1,
                "model2": m2,
            }
        )

        wins[b1] += 1
        totals[b1] += 1
        totals[b2] += 1
        if b1 not in img_meta:
            img_meta[b1] = {"image_name": b1, "rel_path": p1, "prompt": prompt, "model": m1}
        if b2 not in img_meta:
            img_meta[b2] = {"image_name": b2, "rel_path": p2, "prompt": prompt, "model": m2}

    df_pairs = pd.DataFrame(pair_rows)
    pairs_csv = os.path.join(HPDV3_DIR, "hpdv3_test_pairs.csv")
    df_pairs.to_csv(pairs_csv, index=False)

    uniq_rows = []
    for bname, meta in sorted(img_meta.items()):
        w = wins[bname]
        t = totals[bname]
        # Laplace-smoothed empirical win rate across test pairs as continuous GT score in (0, 1)
        gt_winrate = (w + 0.5) / (t + 1.0)
        uniq_rows.append(
            {
                "image_name": bname,
                "rel_path": meta["rel_path"],
                "prompt": meta["prompt"],
                "model": meta["model"],
                "num_wins": w,
                "num_pairs": t,
                "gt_score": round(gt_winrate, 6),
            }
        )
    df_uniq = pd.DataFrame(uniq_rows)
    uniq_csv = os.path.join(HPDV3_DIR, "hpdv3_test_unique_images.csv")
    df_uniq.to_csv(uniq_csv, index=False)

    # Consolidate 12 category generation-benchmark prompt files
    bench_rows = []
    for bf in sorted(glob.glob(os.path.join(HPDV3_DIR, "benchmark", "benchmark_*.json"))):
        with open(bf, "r") as f:
            bdata = json.load(f)
        for item in bdata:
            bench_rows.append(
                {
                    "category": item.get("category", ""),
                    "image_file": item.get("image_file", ""),
                    "aspect_ratio": item.get("aspect_ratio", 1.0),
                    "caption": item.get("caption", ""),
                }
            )
    df_bench = pd.DataFrame(bench_rows)
    bench_csv = os.path.join(HPDV3_DIR, "hpdv3_benchmark_prompts_12k.csv")
    df_bench.to_csv(bench_csv, index=False)

    print(f"[OK] Saved {pairs_csv} ({len(df_pairs)} pairs)")
    print(f"[OK] Saved {uniq_csv} ({len(df_uniq)} unique test images)")
    print(f"[OK] Saved {bench_csv} ({len(df_bench)} benchmark prompts across 12 categories)")
    return df_uniq


def verify_images(df_uniq):
    img_dir = os.path.join(HPDV3_DIR, "images")
    if not os.path.isdir(img_dir):
        print(f"[INFO] {img_dir} does not exist yet (awaiting image stream extraction).")
        return

    found_test = 0
    zero_byte_test = 0
    for rel in df_uniq["rel_path"].tolist():
        full_p = os.path.join(HPDV3_DIR, rel)
        if os.path.isfile(full_p):
            found_test += 1
            if os.path.getsize(full_p) == 0:
                zero_byte_test += 1

    total_imgs_on_disk = sum(1 for entry in os.scandir(img_dir) if entry.is_file())
    print(
        f"[VERIFY] Total extracted images in {img_dir}: {total_imgs_on_disk:,} | "
        f"Test split images present: {found_test}/{len(df_uniq)} (zero-byte: {zero_byte_test})"
    )

    manifest = {
        "dataset": "MizzenAI/HPDv3",
        "local_root": HPDV3_DIR,
        "images_dir": img_dir,
        "total_images_on_disk": total_imgs_on_disk,
        "test_pairs_count": 14400,
        "test_unique_images_expected": int(len(df_uniq)),
        "test_unique_images_verified_on_disk": found_test,
        "test_zero_byte_corrupt": zero_byte_test,
        "benchmark_prompts_count": 12000,
        "csv_files": {
            "test_pairs": os.path.join(HPDV3_DIR, "hpdv3_test_pairs.csv"),
            "test_unique_images": os.path.join(HPDV3_DIR, "hpdv3_test_unique_images.csv"),
            "benchmark_prompts_12k": os.path.join(HPDV3_DIR, "hpdv3_benchmark_prompts_12k.csv"),
        },
    }
    manifest_path = os.path.join(HPDV3_DIR, "HPDV3_SETUP_MANIFEST.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Wrote {manifest_path}")


if __name__ == "__main__":
    df_u = build_csvs()
    if "--verify" in sys.argv:
        verify_images(df_u)
