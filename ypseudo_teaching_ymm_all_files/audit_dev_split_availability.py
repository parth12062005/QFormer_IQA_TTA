#!/usr/bin/env python3
"""Read-only audit: which held-out dev data is available (descriptions, caches, GT) and disjoint from the 6 test splits?"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/ypseudo_teaching_ymm_all_files")
sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
import numpy as np, pandas as pd, torch
from train_qformer_best_of_all_v2 import EMBEDDINGS_PT, CROSS_EMBEDDINGS_PT
from eval_balanced_800_all_datasets import EVALMI_VAL800_CACHE_PT

SPLIT = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
val = pd.read_csv(f"{SPLIT}/evalmi_val_full_gen_responses_PT1.csv")
val["image_name"] = val.image_name.astype(str).str.strip()
print("EvalMI val csv rows:", len(val))

v800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
print("val800 cache keys:", list(v800.keys())[:20])
n800 = v800["df"].image_name.astype(str).str.strip()
print("val800 rows:", len(n800), "| in val csv:", n800.isin(val.image_name).sum())

emb = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
print("AE50 evalmi emb entries:", len(emb), "sample key:", list(emb.keys())[:2])
ek = set(map(str, emb.keys()))
val_with_emb = val[val.image_name.isin(ek)]
print("val images with AE50 target emb:", len(val_with_emb))
rest = val_with_emb[~val_with_emb.image_name.isin(set(n800))]
print("  ...not in the 800 test subsample:", len(rest))

for f in ["evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv", "evalmi_train_4desc_Qwen3-VL-8B-Instruct.csv"]:
    d = pd.read_csv(f"/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/{f}")
    nm = d.image_name.astype(str).str.strip()
    print(f, len(d), "| in val csv:", nm.isin(val.image_name).sum())
tr = pd.read_csv(f"{SPLIT}/evalmi_train_full_gen_responses_PT1.csv")
print("train/val image overlap:", len(set(tr.image_name.astype(str).str.strip()) & set(val.image_name)))

pku = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_PT1_normalized.csv")
print("PKU rows:", len(pku), "gt range", pku.gt_score.min(), pku.gt_score.max(), "uniq prompts", pku.prompt.nunique())
pe = torch.load("/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_ae50_embeddings.pt", map_location="cpu", weights_only=False)
print("PKU AE50 entries:", len(pe))
pv = torch.load("/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_vit_cache.pt", map_location="cpu", weights_only=False)
print("PKU vit cache type", type(pv), (list(pv.keys())[:6] if isinstance(pv, dict) else ""))
# overlap with the six test sets' image names (by name)
for nm, p in [("A3K800", "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv")]:
    d = pd.read_csv(p); print(nm, "overlap with PKU:", len(set(d.image_name.astype(str)) & set(pku.image_name.astype(str))))
