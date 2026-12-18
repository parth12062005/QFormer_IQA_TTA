#!/usr/bin/env python3
"""
Prepares the data package to transfer to Google Colab:
1. Copies the CSVs (metadata and existing progress).
2. Creates a list of pending image files so only remaining images can be archived/uploaded.
"""

import os
import pandas as pd

PROJECT_DIR = "/home/ovais/QFormer_IQA_TTA"
CSV_PATH = os.path.join(PROJECT_DIR, "Evalmi_new/evalmi_train_full_gen_responses_PT1.csv")
OUT_CSV  = os.path.join(PROJECT_DIR, "checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv")
IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"

def main():
    df = pd.read_csv(CSV_PATH)
    done_df = pd.read_csv(OUT_CSV, on_bad_lines='skip')
    
    done_images = set(done_df["image_name"].dropna().tolist())
    pending_df = df[~df["image_name"].isin(done_images)].reset_index(drop=True)
    
    print(f"Total dataset images: {len(df)}")
    print(f"Completed images:     {len(done_images)}")
    print(f"Pending images:       {len(pending_df)}")
    
    # Save pending list
    pending_list_path = os.path.join(PROJECT_DIR, "scratch/pending_colab_images.txt")
    with open(pending_list_path, "w") as f:
        for img in pending_df["image_name"]:
            f.write(f"{img}\n")
            
    print(f"\nSaved list of {len(pending_df)} pending images to: {pending_list_path}")
    print("\nTo create a zip of ONLY the remaining images for Google Drive/Colab, run:")
    print(f"  cd {IMG_ROOT} && tar -czf /home/ovais/evalmi_pending_images.tar.gz -T {pending_list_path}")

if __name__ == "__main__":
    main()
