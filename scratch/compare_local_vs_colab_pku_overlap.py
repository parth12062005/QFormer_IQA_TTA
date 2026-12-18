#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Compares the 188 overlapping PKU-AIGIQA-4K images (indices 460..647) that were evaluated by BOTH:
  - Local V100 GPU (float16, batch_size=8)
  - Colab 96GB GPU (bfloat16, batch_size=40)
Computes:
  1. Raw 1024D EVA-CLIP vs. 50D Supervised AE-50 cosine similarity across the 4 quality aspects.
  2. Average absolute difference (|Local - Colab|), std, max, and Pearson correlation for:
     - Per-aspect retrieval expert scores y_ret_k (Tech, Aes, Nat, Defects)
     - Stage 1 MG4 score (y_mg4) & Static Prior (y_pri)
     - Stage 2 MARQ-TTA Pure Score (@25step, beta=0.00) & Final Blended Score (@25step, beta=0.25)
  3. 188-Overlap SRCC/PLCC and Full 800-image SRCC/PLCC when using Local V100 vs. Colab 96GB.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import open_clip

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import compute_srcc_plcc, OUT_DIR, EMBEDDINGS_PT, CROSS_EMBEDDINGS_PT
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import GALLERY_CACHE_PT, SEED, set_seed
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import L10OnlyMeanPoolQFormer, pretokenize_split_batches
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import run_strict_4loss_episodic_tta_with_ycos
from run_a3k_and_pku_800_marq_tta import ASPECTS, LINEAR_DIR, build_data_dict

PKU_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
PKU_PT1_CSV = os.path.join(PKU_DIR, "pku_800_PT1_normalized.csv")
PKU_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv"
PKU_VIT_CACHE_PT = os.path.join(PKU_DIR, "pku_800_vit_cache.pt")
COLAB_CSV = "/tmp/colab_pku_340.csv"


def encode_1024_and_50(df_sub, clip_model, tokenizer, lin_tf, device):
    out_1024, out_50 = {}, {}
    bs = 64
    for i in range(0, len(df_sub), bs):
        sub = df_sub.iloc[i : i + bs]
        names = sub["image_name"].astype(str).tolist()
        b_1024, b_50 = [], []
        for short_name, col_name in ASPECTS:
            texts = sub[col_name].fillna("No description available.").astype(str).tolist()
            toks = tokenizer(texts).to(device)
            with torch.no_grad():
                f1024 = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
                w = lin_tf[short_name]["weight"]
                b = lin_tf[short_name]["bias"]
                f50 = f1024 @ w.T + b
            b_1024.append(f1024.cpu())
            b_50.append(f50.cpu())
        s1024 = torch.stack(b_1024, dim=1)
        s50 = torch.stack(b_50, dim=1)
        for idx, nm in enumerate(names):
            out_1024[nm] = s1024[idx]
            out_50[nm] = s50[idx]
    return out_1024, out_50


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_pt1 = pd.read_csv(PKU_PT1_CSV)
    df_local_full = pd.read_csv(PKU_4DESC_CSV)  # 0..647 are Local V100, 648..799 are Colab 96GB
    df_colab_340 = pd.read_csv(COLAB_CSV)       # 460..799 are Colab 96GB

    local_map = {str(r["image_name"]): r.to_dict() for _, r in df_local_full.iloc[:648].iterrows()}
    colab_map = {str(r["image_name"]): r.to_dict() for _, r in df_colab_340.iterrows()}
    overlap_names = [str(n) for n in df_pt1["image_name"].tolist() if str(n) in local_map and str(n) in colab_map]
    overlap_indices = [i for i, n in enumerate(df_pt1["image_name"].astype(str).tolist()) if n in overlap_names]
    idx = np.array(overlap_indices)
    print(f"\n=== LOCAL V100 vs. COLAB 96GB COMPARISON ON {len(overlap_names)} OVERLAPPING IMAGES (indices 460..647) ===", flush=True)

    # Version A: Local V100 on 460..647
    # Version B: Colab 96GB on 460..647
    rows_B = [colab_map[str(r["image_name"])] if str(r["image_name"]) in colab_map else r.to_dict() for _, r in df_local_full.iterrows()]
    df_B_full = pd.DataFrame(rows_B)
    tmp_b_csv = "/tmp/pku_800_4desc_colab_overlap.csv"
    df_B_full.to_csv(tmp_b_csv, index=False)

    clip_model, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k")
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("EVA01-g-14")
    lin_tf = {}
    for short_name, _ in ASPECTS:
        ckpt = torch.load(os.path.join(LINEAR_DIR, f"{short_name}_encoder_transform.pt"), map_location=device, weights_only=False)
        lin_tf[short_name] = {"weight": ckpt["weight"].to(device), "bias": ckpt["bias"].to(device)}

    emb1024_A, emb50_A = encode_1024_and_50(df_local_full, clip_model, tokenizer, lin_tf, device)
    emb1024_B, emb50_B = encode_1024_and_50(df_B_full, clip_model, tokenizer, lin_tf, device)
    del clip_model
    torch.cuda.empty_cache()

    print("\n--- 1. Embedding Similarity on 188 Overlapping Images (Raw 1024D vs. SAE-50 50D) ---", flush=True)
    for k_idx, (_, col_name) in enumerate(ASPECTS):
        v1024_loc = torch.stack([emb1024_A[n][k_idx] for n in overlap_names])
        v1024_col = torch.stack([emb1024_B[n][k_idx] for n in overlap_names])
        cos_1024 = F.cosine_similarity(v1024_loc, v1024_col, dim=-1).mean().item()

        v50_loc = torch.stack([emb50_A[n][k_idx] for n in overlap_names])
        v50_col = torch.stack([emb50_B[n][k_idx] for n in overlap_names])
        cos_50 = F.cosine_similarity(v50_loc, v50_col, dim=-1).mean().item()
        mae_50 = (v50_loc - v50_col).abs().mean().item()
        print(f"  {col_name:20s} | Raw 1024D CosSim: {cos_1024:.4f} | SAE-50 (50D) CosSim: {cos_50:.4f} | 50D MAE: {mae_50:.4f}", flush=True)

    df_A = load_per_aspect_desc_df(pd.read_csv(PKU_PT1_CSV), PKU_4DESC_CSV)
    df_B = load_per_aspect_desc_df(pd.read_csv(PKU_PT1_CSV), tmp_b_csv)

    d_A = build_data_dict(df_A, os.path.join(PKU_DIR, "images"), PKU_VIT_CACHE_PT, emb50_A, device)
    d_B = build_data_dict(df_B, os.path.join(PKU_DIR, "images"), PKU_VIT_CACHE_PT, emb50_B, device)

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth"), map_location=device, weights_only=False))
    model.eval()

    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth"), map_location=device, weights_only=False))
    meta_net.eval()

    tok_A = pretokenize_split_batches(model, d_A)
    tok_B = pretokenize_split_batches(model, d_B)
    extract_stage1_features_pureret(model, d_A, tok_A, {**emb_evalmi, **emb_cross, **emb50_A}, galleries, device, mask_self=False)
    extract_stage1_features_pureret(model, d_B, tok_B, {**emb_evalmi, **emb_cross, **emb50_B}, galleries, device, mask_self=False)

    pure_A, mg4_A, pri_A, cos_A = run_strict_4loss_episodic_tta_with_ycos(model, meta_net, d_A, tok_A, device, lr=1e-3)
    pure_B, mg4_B, pri_B, cos_B = run_strict_4loss_episodic_tta_with_ycos(model, meta_net, d_B, tok_B, device, lr=1e-3)

    ret_A = d_A["y_aspect_txt_reg"].numpy()
    ret_B = d_B["y_aspect_txt_reg"].numpy()
    print("\n--- 2. Per-Aspect Retrieval Score (y_ret_k) Differences on 188 Overlap Images (scale [0, 1]) ---", flush=True)
    for k_idx, (_, col_name) in enumerate(ASPECTS):
        diff = np.abs(ret_A[idx, k_idx] - ret_B[idx, k_idx])
        r_c = np.corrcoef(ret_A[idx, k_idx], ret_B[idx, k_idx])[0, 1]
        print(f"  {col_name:20s} | Avg |Diff|: {diff.mean():.5f} | Std: {diff.std():.5f} | Max: {diff.max():.5f} | Pearson r: {r_c:.4f}", flush=True)

    gt_800 = d_A["gt"].numpy()
    gt_188 = gt_800[idx]
    final_A_25 = 0.75 * pure_A[25] + 0.25 * pri_A
    final_B_25 = 0.75 * pure_B[25] + 0.25 * pri_B

    print("\n--- 3. Evaluation Value Comparison (188 Overlap Subset & Full 800 Dataset) ---", flush=True)
    items = [
        ("Stage 1 MG4 (y_mg)", mg4_A, mg4_B),
        ("Static Prior (y_pseudo)", pri_A, pri_B),
        ("Pure TTA @05step (b=0.0)", pure_A[5], pure_B[5]),
        ("Pure TTA @15step (b=0.0)", pure_A[15], pure_B[15]),
        ("Pure TTA @25step (b=0.0)", pure_A[25], pure_B[25]),
        ("Final MARQ-TTA @25 (b=.25)", final_A_25, final_B_25),
    ]
    for label, vA, vB in items:
        diff_188 = np.abs(vA[idx] - vB[idx])
        r_188 = np.corrcoef(vA[idx], vB[idx])[0, 1]
        sA_188, pA_188 = compute_srcc_plcc(vA[idx], gt_188)
        sB_188, pB_188 = compute_srcc_plcc(vB[idx], gt_188)
        sA_800, pA_800 = compute_srcc_plcc(vA, gt_800)
        sB_800, pB_800 = compute_srcc_plcc(vB, gt_800)
        print(
            f"  {label:26s} | 188 Avg |Diff|: {diff_188.mean():.5f} (Max: {diff_188.max():.5f}, r={r_188:.4f}) | "
            f"188 SRCC: Local={sA_188:.4f} vs Colab={sB_188:.4f} (d={abs(sA_188-sB_188):.4f}) | "
            f"Full-800 SRCC: Local={sA_800:.4f} vs Colab={sB_800:.4f} (d={abs(sA_800-sB_800):.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
